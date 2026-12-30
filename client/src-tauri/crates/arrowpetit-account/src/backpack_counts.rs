//! How many of each item a backpack scan (扫描背包) saw: the counted sections of the backpack.
//!
//! One number per item, by handbook id: `{"items": {"<id>": n | null}, "unknown", "source": "scan",
//! "updated_at"}`. Null is an item whose number could not be read, `unknown` how many cells were
//! not recognized. As long as there are such cells, an item counted before and not seen now may
//! be one of them: it keeps its earlier number under `"carried"`, with `"carried_at"` for the
//! oldest of them. Without such cells it is gone.
//!
//! The ingredients a scan sees are not in these sections: each has one count, with its star levels,
//! in the inventory that the stove scan fills too (`cuisine`).
use std::path::Path;

use serde_json::{json, Map, Value};

use super::backpack::read_backpack;
use super::cuisine::{
    lock_store, merge_scanned_ingredients, now, read_ingredients, save_backpack, select_key, valid_material_id,
    ScannedIngredients,
};
use arrowpetit_storage::get_app_data_dir;

/// The sections counted this way, one per tab of the backpack.
const SECTIONS: [&str; 6] = ["consumables", "planting", "creatures", "clothing", "furniture", "others"];
const MAX_ITEMS: usize = 4096;
const MAX_COUNT: u64 = 999_999;

/// `{"<id>": n | null}`. `None` when an id or a number is invalid.
fn clean_items(value: &Value) -> Option<Map<String, Value>> {
    let items = value.as_object().filter(|items| items.len() <= MAX_ITEMS)?;
    items
        .iter()
        .all(|(id, count)| {
            valid_material_id(id)
                && (count.is_null() || count.as_u64().is_some_and(|n| (1..=MAX_COUNT).contains(&n)))
        })
        .then(|| items.clone())
}

fn clean_unknown(value: &Value) -> Option<u64> {
    value["unknown"].as_u64().filter(|n| *n <= MAX_COUNT)
}

/// A stored section, or `None` when it is broken: it then reads as never scanned, and the next
/// scan replaces it.
fn clean_section(value: &Value) -> Option<Value> {
    let stamp = value["updated_at"].as_str()?;
    let mut section = json!({
        "items": clean_items(&value["items"])?, "unknown": clean_unknown(value)?,
        "source": "scan", "updated_at": stamp,
    });
    if let Some(carried) = value.get("carried") {
        section["carried"] = json!(clean_items(carried)?);
        section["carried_at"] = json!(value["carried_at"].as_str()?);
    }
    Some(section)
}

/// What the scan before counted and this one did not see, and when the oldest of it was read. At most
/// `MAX_ITEMS`, the newer ones first: with more, the whole section would read as broken.
fn carried(previous: &Value, items: &Map<String, Value>) -> Option<(Map<String, Value>, String)> {
    let mut kept = Map::new();
    let mut oldest: Option<&str> = None;
    for (counts, stamp) in [("items", "updated_at"), ("carried", "carried_at")] {
        let Some((counts, stamp)) = previous[counts].as_object().zip(previous[stamp].as_str())
        else {
            continue;
        };
        for (id, count) in counts {
            if kept.len() < MAX_ITEMS && !items.contains_key(id) && !kept.contains_key(id) {
                kept.insert(id.clone(), count.clone());
                oldest = Some(oldest.map_or(stamp, |at| at.min(stamp)));
            }
        }
    }
    oldest.map(|at| (kept, at.to_string()))
}

fn response(root: &Path, selected: &str, active: Option<&str>) -> Result<Value, String> {
    let stored = read_backpack(root, selected)?.sections;
    let sections: Map<String, Value> = SECTIONS
        .iter()
        .filter_map(|name| Some((name.to_string(), clean_section(stored.get(*name)?)?)))
        .collect();
    // A broken inventory is reported where it is used, in the cooking workbench. The items counted
    // here do not depend on it.
    let ingredients = read_ingredients(root, selected).unwrap_or(Value::Null);
    Ok(json!({
        "selected_key": selected, "active_key": active,
        "sections": sections, "ingredients": ingredients,
    }))
}

fn get_backpack_in(root: &Path, account_key: Option<&str>) -> Result<Value, String> {
    let (selected, active) = select_key(root, account_key)?;
    response(root, &selected, active.as_deref())
}

/// Replace the scanned sections, `{"<section>": {"items": {"<id>": n | null}, "unknown": n}}`, and
/// keep the others. `ingredients` is what the same scan found of them (`ScannedIngredients`). All of
/// it is saved or none.
/// `account_key` is the account the scan read, never a fallback: the one open in the client may have
/// changed since.
fn save_backpack_scan_in(
    root: &Path,
    account_key: &str,
    scanned: &Map<String, Value>,
    ingredients: Option<&Value>,
) -> Result<Value, String> {
    let ingredients = ingredients
        .map(|found| ScannedIngredients::from_value(found).ok_or("背包扫描结果格式无效。"))
        .transpose()?;
    let mut clean = Vec::with_capacity(scanned.len());
    for (name, scan) in scanned {
        let section = SECTIONS.contains(&name.as_str()).then_some(name.as_str());
        let scan = clean_items(&scan["items"]).zip(clean_unknown(scan));
        clean.push(section.zip(scan).ok_or("背包扫描结果格式无效。")?);
    }
    let (selected, active) = select_key(root, Some(account_key))?;
    if selected != account_key {
        return Err("背包扫描结果没有写明是哪个账号的。".into());
    }
    let _lock = lock_store(root)?;
    let mut backpack = read_backpack(root, &selected)?;
    let stamp = now();
    for (name, (items, unknown)) in clean {
        let previous = backpack.sections.get(name).and_then(clean_section);
        let kept = previous
            .filter(|_| unknown > 0)
            .and_then(|previous| carried(&previous, &items));
        let mut section = json!({ "items": items, "unknown": unknown, "source": "scan", "updated_at": stamp });
        if let Some((kept, at)) = kept {
            section["carried"] = json!(kept);
            section["carried_at"] = json!(at);
        }
        backpack.set(name, section);
    }
    if let Some(ingredients) = ingredients {
        merge_scanned_ingredients(root, &selected, &mut backpack, &ingredients, &stamp)?;
    }
    save_backpack(root, &selected, &backpack, &stamp)?;
    response(root, &selected, active.as_deref())
}

/// The counted sections of one account's backpack and its ingredients (the current account without
/// a key).
pub async fn get_backpack(account_key: Option<String>) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    tokio::task::spawn_blocking(move || get_backpack_in(&root, account_key.as_deref()))
        .await
        .map_err(|error| error.to_string())?
}

/// Save what a backpack scan counted, then call `notify` so other clients reload.
pub async fn save_backpack_scan(
    notify: impl FnOnce(),
    account_key: String,
    sections: Map<String, Value>,
    ingredients: Option<Value>,
) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    let result = tokio::task::spawn_blocking(move || {
        save_backpack_scan_in(&root, &account_key, &sections, ingredients.as_ref())
    })
    .await
    .map_err(|error| error.to_string())??;
    notify();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backpack::{backpack_path, write_section, INGREDIENTS};
    use crate::make_temp_root;

    fn save(root: &Path, scanned: Value) -> Result<Value, String> {
        save_backpack_scan_in(root, "CN:500000001", scanned.as_object().unwrap(), None)
    }

    fn save_ingredients(root: &Path, found: Value) -> Result<Value, String> {
        let creatures = json!({ "creatures": { "items": { "44097": 3 }, "unknown": 0 } });
        let sections = creatures.as_object().unwrap();
        Ok(save_backpack_scan_in(root, "CN:500000001", sections, Some(&found))?["ingredients"].clone())
    }

    /// Set a stored section's time, so that a test can tell two scans apart.
    fn date(root: &Path, name: &str, stamp: &str) {
        let mut section = read_backpack(root, "CN:500000001").unwrap().sections[name].clone();
        section["updated_at"] = json!(stamp);
        write_section(root, "CN:500000001", name, &section, stamp).unwrap();
    }

    #[test]
    fn a_scan_replaces_its_sections_and_keeps_the_rest_of_the_backpack() {
        let root = make_temp_root("backpack-scan");
        let ingredients = json!({ "items": { "1001": [1, 2, 3] }, "source": "scan" });
        write_section(&root, "CN:500000001", INGREDIENTS, &ingredients, "2026-01-01T00:00:00Z").unwrap();
        save(&root, json!({ "clothing": { "items": { "7": 1 }, "unknown": 0 } })).unwrap();
        let view = save(&root, json!({ "furniture": { "items": { "1": 26, "2": null }, "unknown": 0 } })).unwrap();
        assert_eq!(view["selected_key"], "CN:500000001");
        assert_eq!(view["sections"]["furniture"]["items"], json!({ "1": 26, "2": null }));
        assert_eq!(view["sections"]["clothing"]["items"], json!({ "7": 1 }));
        assert!(view["sections"].get(INGREDIENTS).is_none());
        assert_eq!(view["ingredients"]["items"], json!({ "1001": [1, 2, 3] }));
        let stored = read_backpack(&root, "CN:500000001").unwrap().sections;
        assert_eq!(stored[INGREDIENTS], ingredients);
        assert_eq!(get_backpack_in(&root, Some("CN:500000001")).unwrap(), view);
        // Another account has its own backpack.
        let other = get_backpack_in(&root, Some("CN:500000002")).unwrap();
        assert_eq!((&other["sections"], &other["ingredients"]), (&json!({}), &Value::Null));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_goes_to_the_account_it_read_and_to_no_other() {
        let root = make_temp_root("backpack-account");
        let sign_in = |key: &str| {
            let index = root.join("config/accounts/index.json");
            std::fs::create_dir_all(index.parent().unwrap()).unwrap();
            std::fs::write(index, json!({ "active_game_account": key }).to_string()).unwrap();
        };
        let furniture = |count: u64| json!({ "furniture": { "items": { "1101": count }, "unknown": 0 } });
        let bytes = |key: &str| std::fs::read(backpack_path(&root, key)).unwrap();
        save(&root, furniture(8)).unwrap();
        let other = furniture(2);
        save_backpack_scan_in(&root, "CN:500000002", other.as_object().unwrap(), None).unwrap();
        let second = bytes("CN:500000002");
        // The client went on to the second account while the first one was scanned.
        sign_in("CN:500000002");
        let view = save(&root, furniture(3)).unwrap();
        assert_eq!((&view["selected_key"], &view["active_key"]), (&json!("CN:500000001"), &json!("CN:500000002")));
        assert_eq!(view["sections"]["furniture"]["items"], json!({ "1101": 3 }));
        assert_eq!(bytes("CN:500000002"), second);
        let first = bytes("CN:500000001");
        // Without an account there is nothing to fall back to, signed in or not.
        for active in ["CN:500000002", ""] {
            sign_in(active);
            for key in ["", " ", " CN:500000001", "CN:x", "../x"] {
                assert!(save_backpack_scan_in(&root, key, other.as_object().unwrap(), None).is_err(), "{key:?}");
            }
        }
        assert_eq!((bytes("CN:500000001"), bytes("CN:500000002")), (first, second));
        assert!(!backpack_path(&root, "default").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_was_not_seen_is_kept_only_while_cells_were_not_recognized() {
        let root = make_temp_root("backpack-carried");
        let scan = |items: Value, unknown: u64| {
            save(&root, json!({ "furniture": { "items": items, "unknown": unknown } })).unwrap()
                ["sections"]["furniture"].clone()
        };
        assert!(scan(json!({ "1": 5, "2": 3, "3": null }), 1).get("carried").is_none());
        date(&root, "furniture", "2026-01-01T00:00:00Z");
        let second = scan(json!({ "1": 4 }), 2);
        assert_eq!(second["items"], json!({ "1": 4 }));
        assert_eq!(second["carried"], json!({ "2": 3, "3": null }));
        assert_eq!(second["carried_at"], "2026-01-01T00:00:00Z");
        // Seen again it is no longer carried; what is missing longer keeps the oldest time.
        date(&root, "furniture", "2026-02-02T00:00:00Z");
        let third = scan(json!({ "2": 1 }), 1);
        assert_eq!(third["carried"], json!({ "1": 4, "3": null }));
        assert_eq!(third["carried_at"], "2026-01-01T00:00:00Z");
        // Every cell was recognized: what is not there is gone.
        let last = scan(json!({ "2": 1 }), 0);
        assert!(last.get("carried").is_none() && last.get("carried_at").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn no_more_is_carried_than_a_section_may_hold() {
        let items = |from: usize, to: usize| (from..to).map(|id| (id.to_string(), json!(1))).collect::<Map<_, _>>();
        let previous = json!({
            "items": items(1, 3001), "updated_at": "2026-01-02T00:00:00Z",
            "carried": items(3001, 6001), "carried_at": "2026-01-01T00:00:00Z",
        });
        let (kept, _) = carried(&previous, &Map::new()).unwrap();
        assert_eq!(kept.len(), MAX_ITEMS);
        assert!(clean_items(&json!(kept)).is_some());
        assert!((1..3001).all(|id| kept.contains_key(&id.to_string())), "the newer ones first");
    }

    #[test]
    fn ingredients_a_scan_is_certain_about_change_and_the_others_stay() {
        let root = make_temp_root("backpack-ingredients");
        let before = json!({
            "items": { "41001": [5, 1, 0], "41002": [9, 0, 0], "41003": [2, 0, 0], "50130": [18] },
            "source": "manual", "updated_at": "2026-01-01T00:00:00Z", "coverage": "partial",
            "unresolved": [
                { "rank": 1, "stars": 1, "count": null, "material": "41001" },
                { "rank": 0, "stars": 0, "count": 7 },
            ],
        });
        write_section(&root, "CN:500000001", INGREDIENTS, &before, "2026-01-01T00:00:00Z").unwrap();
        let unread = json!({ "rank": 2, "stars": 1, "count": null, "material": "41003" });
        let after = save_ingredients(&root, json!({
            "items": { "41001": [6, 2, 1], "41004": [1, 0, 0] }, "gone": ["41002"], "doubtful": [],
            "unresolved": [unread], "full": false,
        })).unwrap();
        // 41002 is gone, 41003 there but not read, and the mushrooms were not looked at.
        assert_eq!(after["items"], json!({ "41001": [6, 2, 1], "41004": [1, 0, 0], "50130": [18] }));
        assert_eq!(after["unresolved"], json!([{ "rank": 0, "stars": 0, "count": 7 }, unread]));
        assert_eq!((&after["source"], &after["coverage"]), (&json!("scan"), &json!("partial")));
        assert_ne!(after["updated_at"], before["updated_at"]);
        // The stove page reads the same inventory.
        let record = crate::cuisine::read_cuisine_record_in(&root, Some("CN:500000001")).unwrap();
        assert_eq!(record["record"]["inventory"], after);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_a_doubtful_tab_did_not_show_is_an_old_count_and_no_longer_a_known_one() {
        let root = make_temp_root("backpack-doubtful");
        let (first, second) = ("2026-01-01T00:00:00Z", "2026-02-02T00:00:00Z");
        let before = json!({
            "items": { "41001": [5, 1, 0], "41002": [9, 0, 0], "50130": [18] }, "source": "scan", "updated_at": second,
        });
        write_section(&root, "CN:500000001", INGREDIENTS, &before, second).unwrap();
        // A creature tab with one cell not recognized: 41001 was seen with one star, 41002 not at all.
        let scan = |items: Value| json!({
            "items": items, "gone": [], "doubtful": ["41001", "41002", "41003"], "unresolved": [], "full": false,
        });
        let after = save_ingredients(&root, scan(json!({ "41001": [7, 0, 0] }))).unwrap();
        assert_eq!(after["items"], json!({ "41001": [7, 0, 0], "50130": [18] }));
        assert_eq!(after["carried"], json!({ "41001": [0, 1, 0], "41002": [9, 0, 0] }));
        assert_eq!((&after["coverage"], &after["carried_at"]), (&json!("partial"), &json!(second)));
        // The older of two times stays, a level that is seen again is known again.
        let mut older = after.clone();
        older["carried_at"] = json!(first);
        write_section(&root, "CN:500000001", INGREDIENTS, &older, second).unwrap();
        let after = save_ingredients(&root, scan(json!({ "41002": [4, 0, 0] }))).unwrap();
        assert_eq!(after["items"], json!({ "41002": [4, 0, 0], "50130": [18] }));
        assert_eq!(after["carried"], json!({ "41001": [7, 1, 0] }));
        assert_eq!(after["carried_at"], first);
        // Only a tab read without a doubt says that something is used up.
        let sure = json!({
            "items": { "41002": [4, 0, 0] }, "gone": ["41001", "41003"], "doubtful": [], "unresolved": [], "full": false,
        });
        let after = save_ingredients(&root, sure).unwrap();
        assert_eq!(after["items"], json!({ "41002": [4, 0, 0], "50130": [18] }));
        assert!(after.get("carried").is_none() && after.get("carried_at").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_of_every_ingredient_is_the_whole_inventory() {
        let root = make_temp_root("backpack-all-ingredients");
        let found = |full: bool| json!({ "items": { "50130": [4] }, "gone": [], "doubtful": [], "unresolved": [], "full": full });
        // The first one ever, of one tab only, does not say that there is nothing else.
        assert_eq!(save_ingredients(&root, found(false)).unwrap()["coverage"], "partial");
        let before = json!({ "items": { "41002": [9, 0, 0] }, "coverage": "partial", "carried": { "41001": [1, 0, 0] } });
        write_section(&root, "CN:500000001", INGREDIENTS, &before, "2026-01-01T00:00:00Z").unwrap();
        let after = save_ingredients(&root, found(true)).unwrap();
        assert_eq!(after["items"], json!({ "50130": [4] }));
        assert!(["coverage", "carried", "unresolved"].iter().all(|field| after.get(*field).is_none()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ingredients_still_in_the_old_place_are_moved_and_malformed_ones_refused() {
        let root = make_temp_root("backpack-old-ingredients");
        let path = root.join("config/cuisine/CN/500000001.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let old = json!({
            "schema_version": 1, "cooking_level": 7, "recipes": {},
            "inventory": { "items": { "41001": [5, 1, 0], "50130": [18] }, "source": "scan" },
        });
        std::fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        for bad in [
            json!({ "items": { "41001": 3 }, "gone": [], "doubtful": [], "unresolved": [], "full": false }),
            json!({ "items": {}, "gone": ["x"], "doubtful": [], "unresolved": [], "full": false }),
            json!({ "items": {}, "gone": [], "doubtful": [], "unresolved": [{ "rank": 1 }], "full": false }),
            json!({ "items": {}, "gone": [], "doubtful": [], "unresolved": [] }),
            json!({ "items": {}, "gone": [], "unresolved": [], "full": false }),
            json!({ "items": {}, "gone": [], "doubtful": ["x"], "unresolved": [], "full": false }),
        ] {
            assert!(save_ingredients(&root, bad).is_err());
        }
        assert!(!backpack_path(&root, "CN:500000001").exists());
        let nothing = json!({ "items": {}, "gone": [], "doubtful": [], "unresolved": [], "full": false });
        assert_eq!(save_ingredients(&root, nothing).unwrap()["items"], old["inventory"]["items"]);
        let found = json!({ "items": { "41001": [7, 0, 0] }, "gone": [], "doubtful": [], "unresolved": [], "full": false });
        let after = save_ingredients(&root, found).unwrap();
        assert_eq!(after["items"], json!({ "41001": [7, 0, 0], "50130": [18] }));
        let own: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!(own.get("inventory").is_none() && own["cooking_level"] == 7);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_is_saved_whole_or_not_at_all() {
        let root = make_temp_root("backpack-whole");
        let own = root.join("config/cuisine/CN/500000001.json");
        let backpack = backpack_path(&root, "CN:500000001");
        std::fs::create_dir_all(own.parent().unwrap()).unwrap();
        save(&root, json!({ "furniture": { "items": { "1101": 8 }, "unknown": 0 } })).unwrap();
        let tabs = json!({
            "clothing": { "items": { "7": 1 }, "unknown": 0 }, "furniture": { "items": { "1101": 3 }, "unknown": 0 },
        });
        let found = json!({
            "items": { "41001": [1, 0, 0] }, "gone": [], "doubtful": [], "full": false,
            "unresolved": [{ "rank": 2, "stars": 1, "count": null, "material": "41003" }],
        });
        let scan = || save_backpack_scan_in(&root, "CN:500000001", tabs.as_object().unwrap(), Some(&found));
        let refused = |why: &str| {
            let files = || [&own, &backpack].map(|path| std::fs::read(path).ok());
            let before = files();
            assert_eq!(scan().unwrap_err(), why);
            assert!(files() == before, "{why}");
        };
        let ingredients = |section: Value| {
            write_section(&root, "CN:500000001", INGREDIENTS, &section, "2026-01-01T00:00:00Z").unwrap();
        };
        // A cooking record that does not read: the ingredients may still be in there.
        std::fs::write(&own, r#"{"schema_version": 2}"#).unwrap();
        refused("料理记录格式无效。");
        std::fs::remove_file(&own).unwrap();
        ingredients(json!({ "items": 3 }));
        refused("背包记录格式无效。");
        // With what is recorded already it would be more than can be read again.
        ingredients(json!({ "items": {}, "unresolved": vec![json!({ "rank": 0, "stars": 0, "count": null }); 4096] }));
        refused("库存格式无效。");
        ingredients(json!({ "items": {} }));
        #[cfg(windows)]
        {
            let _held = crate::hold(&backpack);
            refused("无法保存背包记录。");
        }
        let view = scan().unwrap();
        assert_eq!(view["sections"]["furniture"]["items"], json!({ "1101": 3 }));
        assert_eq!(view["ingredients"]["items"], json!({ "41001": [1, 0, 0] }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_that_saw_nothing_leaves_no_file() {
        let root = make_temp_root("backpack-no-tabs");
        let nothing = json!({ "items": {}, "gone": [], "doubtful": [], "unresolved": [], "full": false });
        for ingredients in [None, Some(&nothing)] {
            save_backpack_scan_in(&root, "CN:500000001", &Map::new(), ingredients).unwrap();
        }
        assert!(!backpack_path(&root, "CN:500000001").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn a_scan_counts_as_saved_before_the_old_place_of_the_ingredients_is_cleared() {
        let root = make_temp_root("backpack-old-held");
        let own = root.join("config/cuisine/CN/500000001.json");
        std::fs::create_dir_all(own.parent().unwrap()).unwrap();
        let old = json!({
            "schema_version": 1, "cooking_level": 7, "recipes": {},
            "inventory": { "items": { "41001": [5, 1, 0], "50130": [18] }, "source": "scan" },
        });
        std::fs::write(&own, old.to_string()).unwrap();
        let held = crate::hold(&own);
        let found = json!({ "items": { "41001": [7, 0, 0] }, "gone": [], "doubtful": [], "unresolved": [], "full": false });
        let after = save_ingredients(&root, found).unwrap();
        assert_eq!(after["items"], json!({ "41001": [7, 0, 0], "50130": [18] }));
        assert_eq!(std::fs::read_to_string(&own).unwrap(), old.to_string());
        // Both files have them now, and only the backpack is asked.
        let record = || crate::cuisine::read_cuisine_record_in(&root, Some("CN:500000001")).unwrap()["record"].clone();
        assert_eq!((&record()["inventory"], &record()["cooking_level"]), (&after, &json!(7)));
        drop(held);
        // The next change of them clears it.
        let after = save_ingredients(&root, json!({ "items": {}, "gone": ["50130"], "doubtful": [], "unresolved": [], "full": false })).unwrap();
        assert_eq!(after["items"], json!({ "41001": [7, 0, 0] }));
        let left: Value = serde_json::from_slice(&std::fs::read(&own).unwrap()).unwrap();
        assert!(left.get("inventory").is_none() && left["cooking_level"] == 7);
        assert_eq!(record()["inventory"], after);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_malformed_scan_is_refused_and_a_broken_section_reads_as_never_scanned() {
        let root = make_temp_root("backpack-bad-scan");
        for bad in [
            json!({ "ingredients": { "items": {}, "unknown": 0 } }),
            json!({ "furniture": { "items": { "1": 0 }, "unknown": 0 } }),
            json!({ "furniture": { "items": { "x": 1 }, "unknown": 0 } }),
            json!({ "furniture": { "items": {}, "unknown": -1 } }),
            json!({ "furniture": { "items": {} } }),
            json!({ "clothing": { "items": { "1": 1 }, "unknown": 0 }, "furniture": null }),
        ] {
            assert!(save(&root, bad).is_err());
        }
        assert!(!backpack_path(&root, "CN:500000001").exists());
        write_section(&root, "CN:500000001", "furniture", &json!({ "items": 3 }), "2026-01-01T00:00:00Z").unwrap();
        let view = get_backpack_in(&root, Some("CN:500000001")).unwrap();
        assert_eq!(view["sections"], json!({}));
        let view = save(&root, json!({ "furniture": { "items": { "1": 1 }, "unknown": 9 } })).unwrap();
        assert_eq!(view["sections"]["furniture"]["items"], json!({ "1": 1 }));
        // A broken inventory leaves the counted items readable.
        write_section(&root, "CN:500000001", INGREDIENTS, &json!({ "items": 3 }), "2026-01-01T00:00:00Z").unwrap();
        let view = get_backpack_in(&root, Some("CN:500000001")).unwrap();
        assert_eq!(view["sections"]["furniture"]["items"], json!({ "1": 1 }));
        assert!(view["ingredients"].is_null());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_backpack_in_an_unknown_format_is_not_overwritten() {
        let root = make_temp_root("backpack-scan-format");
        let path = backpack_path(&root, "CN:500000001");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, br#"{"schema_version": 2, "sections": {}}"#).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(get_backpack_in(&root, Some("CN:500000001")).is_err());
        assert!(save(&root, json!({ "furniture": { "items": {}, "unknown": 0 } })).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        std::fs::remove_dir_all(root).unwrap();
    }
}
