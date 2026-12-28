//! Read-only inspection of a running `tequila.exe` process for Discord Rich Presence.
//!
//! All offsets below are for retail build `1.0.2.1` (`b99f876b`) and are only read
//! after confirming the target process maps `larp-image-b99f876b*.dll`.
//! No memory is ever written to the game process.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ScreenState {
    Loading,
    Frontend,
    Paused,
    MapOrMenu,
    Shop,
    Cutscene,
    InWorld,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TravelMode {
    OnFoot,
    Driving,
    Boating,
    Flying,
    Passenger,
}

impl TravelMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::OnFoot => "On foot",
            Self::Driving => "Driving",
            Self::Boating => "Boating",
            Self::Flying => "Flying",
            Self::Passenger => "Riding passenger",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GameSnapshot {
    pub pid: u32,
    pub started_at: u64,
    pub telemetry_available: bool,
    pub screen: ScreenState,
    pub sys_paused: bool,
    pub on_mission: bool,
    pub travel: TravelMode,
    pub coords: Option<[f32; 3]>,
    pub region: Option<String>,
    pub parent_region: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionDef {
    pub name: String,
    #[serde(default)]
    pub parent: Option<String>,
    /// Axis-aligned bounding box: `[min_x, min_y, max_x, max_y]`.
    #[serde(default)]
    pub rect: Option<[f32; 4]>,
    /// Optional closed 2D polygon: `[[x, y], ...]`.
    #[serde(default)]
    pub polygon: Option<Vec<[f32; 2]>>,
    #[serde(default)]
    pub min_z: Option<f32>,
    #[serde(default)]
    pub max_z: Option<f32>,
}

impl RegionDef {
    fn contains(&self, x: f32, y: f32, z: f32) -> Option<f64> {
        if self.min_z.is_some_and(|min| z < min) || self.max_z.is_some_and(|max| z > max) {
            return None;
        }
        if let Some([x0, y0, x1, y1]) = self.rect {
            let (min_x, max_x) = (x0.min(x1), x0.max(x1));
            let (min_y, max_y) = (y0.min(y1), y0.max(y1));
            if x >= min_x && x <= max_x && y >= min_y && y <= max_y {
                return Some(f64::from(max_x - min_x) * f64::from(max_y - min_y));
            }
            return None;
        }
        if let Some(poly) = &self.polygon
            && poly.len() >= 3
            && point_in_polygon(x, y, poly)
        {
            return Some(polygon_area(poly));
        }
        None
    }
}

fn point_in_polygon(x: f32, y: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let crosses = (yi > y) != (yj > y);
        if crosses {
            let hit_x = xj + (y - yj) * (xi - xj) / (yi - yj);
            if x < hit_x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn polygon_area(poly: &[[f32; 2]]) -> f64 {
    let mut sum = 0.0f64;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        sum += (f64::from(poly[j][0]) + f64::from(poly[i][0]))
            * (f64::from(poly[j][1]) - f64::from(poly[i][1]));
        j = i;
    }
    (sum * 0.5).abs()
}

pub struct RegionTable {
    path: PathBuf,
    last_modified: Option<SystemTime>,
    regions: Vec<RegionDef>,
}

impl RegionTable {
    pub fn new(base: &Path) -> Self {
        let mut table = Self {
            path: base.join("discord-regions.json"),
            last_modified: None,
            regions: Vec::new(),
        };
        table.reload_if_changed();
        table
    }

    pub fn reload_if_changed(&mut self) {
        let modified = fs::metadata(&self.path).and_then(|m| m.modified()).ok();
        if modified == self.last_modified {
            return;
        }
        self.last_modified = modified;
        let Ok(text) = fs::read_to_string(&self.path) else {
            self.regions.clear();
            return;
        };
        self.regions = serde_json::from_str::<Vec<RegionDef>>(&text).unwrap_or_default();
    }

    pub fn lookup(&self, [x, y, z]: [f32; 3]) -> Option<(&str, Option<&str>)> {
        self.regions
            .iter()
            .filter_map(|region| region.contains(x, y, z).map(|area| (area, region)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, region)| (region.name.as_str(), region.parent.as_deref()))
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

mod win;

/// The running game, if one is. Its memory is read for what the player is
/// doing only with `regions`.
pub fn sample(preferred_pid: Option<u32>, regions: Option<&RegionTable>) -> Option<GameSnapshot> {
    win::sample(preferred_pid, regions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_matching_prefers_smallest_enclosing_zone() {
        let mut table = RegionTable {
            path: PathBuf::new(),
            last_modified: None,
            regions: vec![
                RegionDef {
                    name: "Vice City".into(),
                    parent: None,
                    rect: Some([0.0, 0.0, 1000.0, 1000.0]),
                    polygon: None,
                    min_z: None,
                    max_z: None,
                },
                RegionDef {
                    name: "Vice Beach".into(),
                    parent: Some("Vice City".into()),
                    polygon: Some(vec![[500.0, 0.0], [900.0, 0.0], [900.0, 400.0], [500.0, 400.0]]),
                    rect: None,
                    min_z: None,
                    max_z: None,
                },
            ],
        };
        assert_eq!(table.lookup([100.0, 100.0, 10.0]), Some(("Vice City", None)));
        assert_eq!(
            table.lookup([600.0, 200.0, 10.0]),
            Some(("Vice Beach", Some("Vice City")))
        );
        assert_eq!(table.lookup([-50.0, 200.0, 10.0]), None);
        table.regions[1].min_z = Some(50.0);
        assert_eq!(table.lookup([600.0, 200.0, 10.0]), Some(("Vice City", None)));
    }
}
