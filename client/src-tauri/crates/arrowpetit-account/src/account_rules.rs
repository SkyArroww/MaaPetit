//! Account identity and selection preferences shared by local journals.
use arrowpetit_storage::read_json;
use serde_json::Value;
use std::path::Path;

pub(super) fn account_uid(key: &str) -> Option<&str> {
    key.strip_prefix("CN:")
        .filter(|uid| !uid.is_empty() && uid.len() <= 32 && uid.bytes().all(|c| c.is_ascii_digit()))
}

pub(super) fn valid_account_key(key: &str) -> bool {
    account_uid(key).is_some()
}

/// Legacy cuisine and redemption records can also contain a bare UID.
pub(super) fn normalize_account_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "default" {
        return "default".to_string();
    }
    if valid_account_key(trimmed) {
        return trimmed.to_string();
    }
    if (6..=32).contains(&trimmed.len()) && trimmed.bytes().all(|c| c.is_ascii_digit()) {
        return format!("CN:{trimmed}");
    }
    "default".to_string()
}

pub(super) fn multi_account_stats_enabled_in(root: &Path) -> bool {
    read_multi_account_stats(root).unwrap_or(true)
}

pub(super) fn read_multi_account_stats(root: &Path) -> Result<bool, String> {
    let cfg_path = root.join("config/mxu-ArrowPetit.json");
    let doc = read_json(&cfg_path)?.unwrap_or_default();
    Ok(doc.get("settings")
        .and_then(|s| s.get("multiAccountStats"))
        .and_then(Value::as_bool)
        .unwrap_or(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_temp_root;

    #[test]
    fn multi_account_stats_enabled_defaults_true_and_honors_false() {
        let root = make_temp_root("toggle");
        assert!(multi_account_stats_enabled_in(&root));

        let cfg_dir = root.join("config");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        let cfg_path = cfg_dir.join("mxu-ArrowPetit.json");

        std::fs::write(&cfg_path, r#"{"settings":{}}"#).unwrap();
        assert!(multi_account_stats_enabled_in(&root));

        std::fs::write(&cfg_path, r#"{"settings":{"multiAccountStats":true}}"#).unwrap();
        assert!(multi_account_stats_enabled_in(&root));

        std::fs::write(&cfg_path, r#"{"settings":{"multiAccountStats":false}}"#).unwrap();
        assert!(!multi_account_stats_enabled_in(&root));

        let _ = std::fs::remove_dir_all(&root);
    }
}
