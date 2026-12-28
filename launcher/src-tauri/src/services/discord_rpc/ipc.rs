use std::{
    ffi::c_void,
    os::windows::ffi::OsStrExt,
    path::Path,
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

use super::{PresencePayload, encode_frame};

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const OPEN_EXISTING: u32 = 3;
const INVALID_HANDLE_VALUE: isize = -1;

const OP_HANDSHAKE: u32 = 0;
const OP_FRAME: u32 = 1;
const OP_CLOSE: u32 = 2;
const OP_PING: u32 = 3;
const OP_PONG: u32 = 4;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        name: *const u16,
        access: u32,
        share: u32,
        security: *const c_void,
        creation: u32,
        flags: u32,
        template: isize,
    ) -> isize;
    fn ReadFile(
        file: isize,
        buf: *mut c_void,
        len: u32,
        read: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
    fn WriteFile(
        file: isize,
        buf: *const c_void,
        len: u32,
        written: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
    fn PeekNamedPipe(
        pipe: isize,
        buf: *mut c_void,
        buf_size: u32,
        bytes_read: *mut u32,
        total_avail: *mut u32,
        left: *mut u32,
    ) -> i32;
    fn CloseHandle(handle: isize) -> i32;
}

pub struct Client {
    handle: isize,
}

impl Drop for Client {
    fn drop(&mut self) {
        if self.handle != 0 && self.handle != INVALID_HANDLE_VALUE {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

impl Client {
    pub fn connect(client_id: &str) -> Result<Self, String> {
        let mut last_err = "Discord desktop app not running".to_owned();
        for slot in 0..10 {
            let pipe_name = format!(r"\\.\pipe\discord-ipc-{slot}");
            let wide: Vec<u16> = Path::new(&pipe_name)
                .as_os_str()
                .encode_wide()
                .chain(Some(0))
                .collect();
            let handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    0,
                    0,
                )
            };
            if handle == INVALID_HANDLE_VALUE || handle == 0 {
                continue;
            }
            let mut client = Self { handle };
            match client.handshake(client_id) {
                Ok(()) => return Ok(client),
                Err(err) => last_err = err,
            }
        }
        Err(last_err)
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut offset = 0usize;
        while offset < bytes.len() {
            let chunk = (bytes.len() - offset).min(u32::MAX as usize) as u32;
            let mut written = 0u32;
            let ok = unsafe {
                WriteFile(
                    self.handle,
                    bytes[offset..].as_ptr().cast(),
                    chunk,
                    &mut written,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 || written == 0 {
                return Err("pipe write failed".into());
            }
            offset += written as usize;
        }
        Ok(())
    }

    fn available(&self) -> Result<u32, String> {
        let mut avail = 0u32;
        let ok = unsafe {
            PeekNamedPipe(
                self.handle,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                &mut avail,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return Err("pipe closed".into());
        }
        Ok(avail)
    }

    fn read_exact(&mut self, buf: &mut [u8], deadline: Instant) -> Result<(), String> {
        let mut offset = 0usize;
        while offset < buf.len() {
            let avail = self.available()?;
            if avail == 0 {
                if Instant::now() >= deadline {
                    return Err("timed out waiting for Discord".into());
                }
                thread::sleep(Duration::from_millis(15));
                continue;
            }
            let want = (buf.len() - offset).min(avail as usize) as u32;
            let mut read = 0u32;
            let ok = unsafe {
                ReadFile(
                    self.handle,
                    buf[offset..].as_mut_ptr().cast(),
                    want,
                    &mut read,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 || read == 0 {
                return Err("pipe read failed".into());
            }
            offset += read as usize;
        }
        Ok(())
    }

    fn read_frame(&mut self, deadline: Instant) -> Result<(u32, Value), String> {
        let mut header = [0u8; 8];
        self.read_exact(&mut header, deadline)?;
        let op = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if len > 1024 * 1024 {
            return Err("oversized frame from Discord".into());
        }
        let mut body = vec![0u8; len];
        if len > 0 {
            self.read_exact(&mut body, deadline)?;
        }
        let value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        Ok((op, value))
    }

    fn handshake(&mut self, client_id: &str) -> Result<(), String> {
        let frame = encode_frame(OP_HANDSHAKE, &json!({ "v": 1, "client_id": client_id }));
        self.write_all(&frame)?;
        let deadline = Instant::now() + Duration::from_secs(3);
        let (op, value) = self.read_frame(deadline)?;
        if op == OP_CLOSE {
            let msg = value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Invalid Discord Application ID");
            return Err(msg.to_owned());
        }
        if op != OP_FRAME {
            return Err("unexpected Discord handshake reply".into());
        }
        Ok(())
    }

    pub fn poll_incoming(&mut self) -> Result<(), String> {
        while self.available()? >= 8 {
            let deadline = Instant::now() + Duration::from_millis(500);
            let (op, value) = self.read_frame(deadline)?;
            match op {
                OP_CLOSE => {
                    let msg = value
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("closed by Discord");
                    return Err(msg.to_owned());
                }
                OP_PING => {
                    let pong = encode_frame(OP_PONG, &value);
                    self.write_all(&pong)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn set_activity(
        &mut self,
        payload: &PresencePayload,
        large_image: &str,
        large_text: &str,
        nonce: &mut u64,
    ) -> Result<(), String> {
        let id = *nonce;
        *nonce = nonce.wrapping_add(1);
        let frame = encode_frame(
            OP_FRAME,
            &json!({
                "cmd": "SET_ACTIVITY",
                "args": {
                    "pid": payload.pid,
                    "activity": payload.to_activity_json(large_image, large_text),
                },
                "nonce": id.to_string(),
            }),
        );
        self.write_all(&frame)
    }

    pub fn clear_activity(&mut self, pid: u32, nonce: &mut u64) -> Result<(), String> {
        let id = *nonce;
        *nonce = nonce.wrapping_add(1);
        let frame = encode_frame(
            OP_FRAME,
            &json!({
                "cmd": "SET_ACTIVITY",
                "args": {
                    "pid": pid,
                    "activity": Value::Null,
                },
                "nonce": id.to_string(),
            }),
        );
        self.write_all(&frame)
    }

    pub fn close(mut self) {
        let frame = encode_frame(OP_CLOSE, &json!({}));
        let _ = self.write_all(&frame);
    }
}
