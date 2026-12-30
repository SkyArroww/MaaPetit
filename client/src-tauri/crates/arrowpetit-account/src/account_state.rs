//! UID-scoped journals shared with Python AccountState.
use arrowpetit_storage::{get_app_data_dir, get_exe_directory, read_json};
use serde_json::{json, Value};
use std::path::Path;

use super::account_rules::valid_account_key;

/// An index entry alone cannot establish ownership of a game account.
pub(super) fn read_role(root: &Path, key: &str) -> Result<Option<Value>, String> {
    if !valid_account_key(key) {
        return Err("账号 UID 无效。".into());
    }
    let path = root
        .join("config/accounts/CN")
        .join(format!("{}.json", &key[3..]));
    if !path.try_exists().map_err(|_| "无法读取 UID 账号存档。")? {
        return Ok(None);
    }
    let value = read_json(&path)?.ok_or("无法读取 UID 账号存档。")?;
    if value["schema_version"] != 3
        || value["uid"] != key[3..]
        || value["region"] != "CN"
        || !value["tasks"].is_object()
        || !value["blessing"].is_object()
        || !value["observations"].is_object()
        || value.get("migration").is_some_and(|v| !v.is_object())
    {
        return Err("UID 账号存档格式无效。".into());
    }
    Ok(Some(value))
}

fn read_account_state() -> Result<Value, String> {
    let root = get_app_data_dir()?;
    let index = read_json(&root.join("config/accounts/index.json"))?.unwrap_or(json!({}));
    let key = index["active_game_account"]
        .as_str()
        .filter(|key| valid_account_key(key));
    let account = match key {
        Some(key) => {
            let role = read_role(&root, key)?.ok_or("当前 UID 的账号存档缺失，请恢复对应 JSON。")?;
            Some(role)
        }
        None => None,
    };
    let legacy = if account.is_none() {
        read_json(&root.join("config/account_state.json"))?
    } else {
        None
    };
    let source = account.as_ref().or(legacy.as_ref());
    let tasks = source.map(|v| v["tasks"].clone()).unwrap_or(json!({}));
    let observations = source
        .and_then(|v| v.get("observations"))
        .cloned()
        .unwrap_or(json!({}));
    let blessing = match source.and_then(|v| v.get("blessing")) {
        Some(value) => value.clone(),
        None => json!({
            "inventory": read_json(&root.join("config/blessing/inventory.json"))?,
            "last_scan": read_json(&root.join("config/blessing/last_scan.json"))?,
        }),
    };
    let latest = ["inventory", "last_scan"]
        .iter()
        .filter_map(|name| blessing.get(name).filter(|v| v.is_object()))
        .max_by_key(|v| v["record"]["updated_at"].as_str().unwrap_or(""));
    let summary = latest.map(|value| {
        let mut record = value.clone();
        if let Some(object) = record.as_object_mut() {
            for key in ["organization", "excluded_items", "unresolved", "items"] {
                object.remove(key);
            }
        }
        record
    });
    let resources = get_exe_directory()?.join("resource/data");
    let mut wardrobe = source
        .and_then(|v| v.get("wardrobe"))
        .cloned()
        .unwrap_or(json!({}));
    for name in ["inventory", "last_scan"] {
        if let Some(parts) = wardrobe
            .get_mut(name)
            .and_then(|v| v.get_mut("parts"))
            .and_then(Value::as_object_mut)
        {
            for part in parts.values_mut() {
                if let Some(object) = part.as_object_mut() {
                    object.remove("items");
                }
            }
        }
    }
    Ok(json!({
        "account_key": key, "uid": account.as_ref().and_then(|v| v["uid"].as_str()),
        "tasks": tasks, "observations": observations, "blessing": summary, "wardrobe": wardrobe,
        "catalog": read_json(&resources.join("blessing_catalog.json"))?,
        "rotation": read_json(&resources.join("xinghai_rotation.json"))?,
    }))
}

/// 读取当前激活账号状态快照的核心实现（不依赖 Tauri）。
pub async fn get_account_state() -> Result<Value, String> {
    tokio::task::spawn_blocking(read_account_state)
        .await
        .map_err(|error| error.to_string())?
}

const MAX_SCAN_REPORT_BYTES: u64 = 4 * 1024 * 1024;
const MAX_SCAN_REPORT_READ_ATTEMPTS: usize = 8;

/// agent 扫描游戏画面时写在 `cache/` 下的报告；`label` 是报错时的叫法。
struct ScanReport {
    file: &'static str,
    label: &'static str,
}

const ALBUM_SYNC: ScanReport = ScanReport {
    file: "album-sync.json",
    label: "图鉴同步",
};
const BAG_SCAN: ScanReport = ScanReport {
    file: "bag-scan.json",
    label: "背包扫描",
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanReportError {
    InvalidSession,
    Io(String),
    InvalidData(String),
}

impl std::fmt::Display for ScanReportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSession => f.write_str("扫描会话无效"),
            Self::Io(msg) | Self::InvalidData(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ScanReportError {}

fn valid_scan_session(session: &str) -> bool {
    session.len() == 32
        && session
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(windows)]
fn is_transient_sharing_error(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32))
}

#[cfg(not(windows))]
fn is_transient_sharing_error(_err: &std::io::Error) -> bool {
    false
}

fn read_scan_report_file(path: &Path, label: &str) -> Result<Option<Value>, ScanReportError> {
    use std::io::Read as _;

    for attempt in 0..MAX_SCAN_REPORT_READ_ATTEMPTS {
        match std::fs::File::open(path) {
            Ok(file) => {
                let mut buf = Vec::new();
                match file.take(MAX_SCAN_REPORT_BYTES + 1).read_to_end(&mut buf) {
                    Ok(_) => {
                        if buf.len() as u64 > MAX_SCAN_REPORT_BYTES {
                            return Err(ScanReportError::InvalidData(format!(
                                "{label}缓存文件过大"
                            )));
                        }
                        match serde_json::from_slice::<Value>(&buf) {
                            Ok(value) => return Ok(Some(value)),
                            Err(_) if attempt + 1 < MAX_SCAN_REPORT_READ_ATTEMPTS => {
                                std::thread::sleep(std::time::Duration::from_millis(
                                    20 * (attempt as u64 + 1),
                                ));
                            }
                            Err(_) => {
                                return Err(ScanReportError::InvalidData(format!(
                                    "{label}缓存格式无效"
                                )));
                            }
                        }
                    }
                    Err(err)
                        if is_transient_sharing_error(&err)
                            && attempt + 1 < MAX_SCAN_REPORT_READ_ATTEMPTS =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(
                            20 * (attempt as u64 + 1),
                        ));
                    }
                    Err(err) if is_transient_sharing_error(&err) => {
                        return Err(ScanReportError::Io(format!(
                            "{label}缓存正被占用，请稍后重试"
                        )));
                    }
                    Err(_) => {
                        return Err(ScanReportError::Io(format!("无法读取{label}缓存")));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err)
                if is_transient_sharing_error(&err)
                    && attempt + 1 < MAX_SCAN_REPORT_READ_ATTEMPTS =>
            {
                std::thread::sleep(std::time::Duration::from_millis(
                    20 * (attempt as u64 + 1),
                ));
            }
            Err(err) if is_transient_sharing_error(&err) => {
                return Err(ScanReportError::Io(format!(
                    "{label}缓存正被占用，请稍后重试"
                )));
            }
            Err(_) => {
                return Err(ScanReportError::Io(format!("无法读取{label}缓存")));
            }
        }
    }
    Err(ScanReportError::Io(format!("无法读取{label}缓存")))
}

fn read_scan_report_from_dir(
    data_dir: &Path,
    report: &ScanReport,
    session: &str,
) -> Result<Option<Value>, ScanReportError> {
    if !valid_scan_session(session) {
        return Err(ScanReportError::InvalidSession);
    }
    let path = data_dir.join("cache").join(report.file);
    let value = read_scan_report_file(&path, report.label)?;
    Ok(value.filter(|value| value["session"].as_str() == Some(session)))
}

async fn read_scan_report(
    report: &'static ScanReport,
    session: String,
) -> Result<Option<Value>, ScanReportError> {
    tokio::task::spawn_blocking(move || {
        if !valid_scan_session(&session) {
            return Err(ScanReportError::InvalidSession);
        }
        let data_dir =
            get_app_data_dir().map_err(|_| ScanReportError::Io("无法定位数据目录".into()))?;
        read_scan_report_from_dir(&data_dir, report, &session)
    })
    .await
    .map_err(|_| ScanReportError::Io(format!("读取{}缓存任务失败", report.label)))?
}

/// 读取与当前会话匹配的万象收藏本地扫描缓存（桌面端与 Web API 共用）。
pub async fn read_album_sync(session: String) -> Result<Option<Value>, ScanReportError> {
    read_scan_report(&ALBUM_SYNC, session).await
}

/// 读取与当前会话匹配的背包扫描结果（桌面端与 Web API 共用）。
pub async fn read_bag_scan(session: String) -> Result<Option<Value>, ScanReportError> {
    read_scan_report(&BAG_SCAN, session).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_temp_root;

    #[test]
    fn scan_session_validation_requires_32_lowercase_hex_chars() {
        assert!(valid_scan_session("0123456789abcdef0123456789abcdef"));
        assert!(!valid_scan_session("0123456789abcdef0123456789ABCDEF"));
        assert!(!valid_scan_session(""));
        assert!(!valid_scan_session("short"));
        assert!(!valid_scan_session("../etc/passwd0123456789abcdef012"));
        assert!(!valid_scan_session("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"));
    }

    #[test]
    fn read_scan_report_filters_by_matching_session() {
        let dir = make_temp_root("scan_report_filter");
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let session = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let other = "00000000000000000000000000000000";

        // Missing cache file returns Ok(None).
        assert!(
            read_scan_report_from_dir(&dir, &ALBUM_SYNC, session)
                .unwrap()
                .is_none()
        );

        std::fs::write(
            cache_dir.join("album-sync.json"),
            serde_json::to_string(&json!({
                "session": session,
                "status": "succeeded",
                "lines": ["done"],
                "results": { "fish": { "count": 1, "names": ["草鱼"] } }
            }))
            .unwrap(),
        )
        .unwrap();

        let matched = read_scan_report_from_dir(&dir, &ALBUM_SYNC, session).unwrap();
        assert!(matched.is_some());
        assert_eq!(matched.unwrap()["status"], "succeeded");
        assert!(
            read_scan_report_from_dir(&dir, &ALBUM_SYNC, other)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            read_scan_report_from_dir(&dir, &ALBUM_SYNC, "bad"),
            Err(ScanReportError::InvalidSession)
        );
        // The album's report is not the backpack's.
        assert!(
            read_scan_report_from_dir(&dir, &BAG_SCAN, session)
                .unwrap()
                .is_none()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_scan_report_sanitizes_corrupt_and_oversized_files() {
        let dir = make_temp_root("scan_report_bounds");
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let session = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let path = cache_dir.join("album-sync.json");

        // Corrupt JSON returns InvalidData without leaking host paths.
        std::fs::write(&path, b"{not-json").unwrap();
        let err = read_scan_report_from_dir(&dir, &ALBUM_SYNC, session).unwrap_err();
        assert!(matches!(err, ScanReportError::InvalidData(_)));
        assert_eq!(err.to_string(), "图鉴同步缓存格式无效");

        // Oversized (> 4 MiB) payload is rejected cleanly.
        let oversized = vec![b' '; MAX_SCAN_REPORT_BYTES as usize + 16];
        std::fs::write(&path, oversized).unwrap();
        let err = read_scan_report_from_dir(&dir, &ALBUM_SYNC, session).unwrap_err();
        assert!(matches!(err, ScanReportError::InvalidData(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
