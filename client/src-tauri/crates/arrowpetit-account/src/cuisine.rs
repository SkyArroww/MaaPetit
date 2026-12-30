//! Per-account cooking record: the cooking level, each recipe's state, the
//! ingredient inventory, the ingredients the handbook marks as collected and the
//! dishes ticked as collected in the workbench (or synced from 万象收藏).
//!
//! Stored in `config/cuisine/CN/<uid>.json`, or `config/cuisine/default.json`
//! before any game account is known. The desktop and web clients edit it by
//! hand today; a later recipe scan writes the same file. The inventory lives in the
//! account's backpack (`backpack`), under the same lock; the record read here carries it
//! as `inventory`.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use chrono::{SecondsFormat, Utc};
use serde_json::{json, Map, Value};

use super::account_rules::{normalize_account_key, valid_account_key};
use super::backpack::{backpack_dir, backpack_path, read_backpack, write_section, Backpack, INGREDIENTS};
use super::lock::lock_file;
use arrowpetit_storage::{get_app_data_dir, read_json, write_atomic};

const SCHEMA_VERSION: u64 = 1;
const MAX_COOKING_LEVEL: u64 = 99;
const MAX_RECIPE_ID_LEN: usize = 64;
const MAX_RECIPES: usize = 1024;
const STATES: [&str; 2] = ["locked", "unlocked"];
const SOURCES: [&str; 2] = ["manual", "scan"];
/// In-game proficiency of an unlocked recipe: 0 to master (待掌握, never cooked), 1 beginner,
/// 2 proficient, 3 skilled, 4 perfect.
const MAX_PROFICIENCY: u64 = 4;
const MAX_MATERIALS: usize = 4096;
const MAX_STARS: usize = 3;
const MAX_COUNT: u64 = 999_999;
/// Background rank of an ingredient stack: 0 white, 1 blue, 2 purple, 3 gold.
const MAX_RANK: u64 = 3;
const MAX_NAME_CHARS: usize = 32;
const COLLECTED_SOURCES: [&str; 2] = ["album", "manual"];
/// Material categories that 万象收藏 covers. Forage and basic materials are not in it.
const COLLECTED_CATEGORIES: [&str; 4] = ["aquatic", "coastal", "crop", "flower"];

pub(crate) fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true)
}

pub(crate) fn cuisine_dir(root: &Path) -> PathBuf {
    root.join("config/cuisine")
}

fn record_path(root: &Path, key: &str) -> PathBuf {
    match key.strip_prefix("CN:") {
        Some(uid) => cuisine_dir(root).join("CN").join(format!("{uid}.json")),
        None => cuisine_dir(root).join("default.json"),
    }
}

fn empty_record() -> Value {
    json!({
        "schema_version": SCHEMA_VERSION, "cooking_level": Value::Null, "recipes": {},
        "inventory": Value::Null, "collected": Value::Null, "collected_recipes": Value::Null,
        "updated_at": Value::Null,
    })
}

fn valid_recipe_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_RECIPE_ID_LEN && !id.chars().any(char::is_control)
}

/// Normalize one recipe entry. `None` means the entry is invalid.
fn clean_entry(value: &Value) -> Option<Value> {
    let state = value
        .get("state")?
        .as_str()
        .filter(|s| STATES.contains(s))?;
    let proficiency = match value.get("proficiency") {
        None | Some(Value::Null) => Value::Null,
        Some(level) => {
            let level = level
                .as_u64()
                .filter(|l| (0..=MAX_PROFICIENCY).contains(l))?;
            if state != "unlocked" {
                return None;
            }
            json!(level)
        }
    };
    let source = value
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| SOURCES.contains(s))
        .unwrap_or("manual");
    let updated_at = value
        .get("updated_at")
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(
        json!({ "state": state, "proficiency": proficiency, "source": source, "updated_at": updated_at }),
    )
}

/// Counts per material: `{"<material id>": [count per star]}`; materials without star levels
/// have a single count.
fn clean_counts(value: &Value) -> Option<Map<String, Value>> {
    let items = value.as_object()?;
    if items.len() > MAX_MATERIALS {
        return None;
    }
    let mut clean = Map::new();
    for (id, counts) in items {
        if !valid_material_id(id) {
            return None;
        }
        let counts = counts
            .as_array()
            .filter(|c| (1..=MAX_STARS).contains(&c.len()))?;
        let counts: Option<Vec<u64>> = counts
            .iter()
            .map(|c| c.as_u64().filter(|n| *n <= MAX_COUNT))
            .collect();
        clean.insert(id.clone(), json!(counts?));
    }
    Some(clean)
}

/// A stack the scan saw but did not fully read: `{"rank": 0-3|null, "stars": 0-3, "count": n|null}`,
/// plus `"material"` when the ingredient was named but its count not read, or `"name"` when the
/// name has no material id. A null rank is a slot where no stack was found at all. Anything but
/// an object is refused: every field is optional, so it would otherwise read as a missed slot.
fn clean_unresolved(value: &Value) -> Option<Value> {
    let value = value.as_object()?;
    let rank = match value.get("rank") {
        None | Some(Value::Null) => Value::Null,
        Some(rank) => json!(rank.as_u64().filter(|r| *r <= MAX_RANK)?),
    };
    let stars = match value.get("stars") {
        None | Some(Value::Null) => 0,
        Some(stars) => stars.as_u64().filter(|s| *s <= MAX_STARS as u64)?,
    };
    let count = match value.get("count") {
        None | Some(Value::Null) => Value::Null,
        Some(count) => json!(count.as_u64().filter(|n| *n <= MAX_COUNT)?),
    };
    let mut clean = json!({ "rank": rank, "stars": stars, "count": count });
    if let Some(material) = value.get("material").filter(|m| !m.is_null()) {
        let material = material.as_str().filter(|id| valid_material_id(id))?;
        clean["material"] = json!(material);
    }
    if let Some(name) = value.get("name").filter(|n| !n.is_null()) {
        let name = name.as_str().filter(|n| {
            !n.is_empty() && n.chars().count() <= MAX_NAME_CHARS && !n.chars().any(char::is_control)
        })?;
        clean["name"] = json!(name);
    }
    Some(clean)
}

/// Inventory: `{"items": {"<material id>": [count per star]}, "source", "updated_at"}`.
/// Materials without star levels have a single count.
///
/// A scan adds, only when they say something: `"unresolved"`, stacks seen but not fully read
/// (unknown, never zero); `"coverage": "partial"` when the scan did not cover the whole list,
/// with `"carried"` (counts of the star levels it did not see, kept from before, same shape
/// as `items`) and `"carried_at"`. Without them an inventory is complete and fully read, as
/// every record before these fields. Unknown coverage values are refused; `carried` outside
/// a partial inventory is dropped.
fn clean_inventory(value: &Value) -> Option<Value> {
    if value.is_null() {
        return Some(Value::Null);
    }
    let clean = clean_counts(value.get("items")?)?;
    let source = value
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| SOURCES.contains(s))
        .unwrap_or("manual");
    let updated_at = value
        .get("updated_at")
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut inventory = json!({ "items": clean, "source": source, "updated_at": updated_at });
    if let Some(list) = value.get("unresolved").filter(|v| !v.is_null()) {
        let list = list.as_array().filter(|l| l.len() <= MAX_MATERIALS)?;
        let list: Option<Vec<Value>> = list.iter().map(clean_unresolved).collect();
        let list = list?;
        if !list.is_empty() {
            inventory["unresolved"] = json!(list);
        }
    }
    let partial = match value.get("coverage") {
        None | Some(Value::Null) => false,
        Some(coverage) => match coverage.as_str()? {
            "full" => false,
            "partial" => true,
            _ => return None,
        },
    };
    if partial {
        inventory["coverage"] = json!("partial");
        // Picker surveys can cover only some levels of a material. The other
        // zeros are placeholders, not unreadable stacks from the full scanner.
        if let Some(unread) = value.get("unread_levels").filter(|v| !v.is_null()) {
            let levels = clean_counts(unread)?;
            for (id, missing) in &levels {
                let counts = clean.get(id)?.as_array()?;
                let mut seen = BTreeSet::new();
                for level in missing.as_array()? {
                    let star = level.as_u64()? as usize;
                    if counts.len() != MAX_STARS
                        || !(1..=MAX_STARS).contains(&star)
                        || counts[star - 1] != 0
                        || !seen.insert(star)
                    {
                        return None;
                    }
                }
            }
            if !levels.is_empty() {
                inventory["unread_levels"] = json!(levels);
            }
        }
        if let Some(carried) = value.get("carried").filter(|v| !v.is_null()) {
            let carried = clean_counts(carried)?;
            if !carried.is_empty() {
                inventory["carried"] = json!(carried);
                inventory["carried_at"] = json!(value.get("carried_at").and_then(Value::as_str));
            }
        }
    }
    Some(inventory)
}

pub(crate) fn valid_material_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 10 && id.bytes().all(|b| b.is_ascii_digit())
}

/// Collected ingredients: `{"items": ["<material id>"], "categories": [...], "source", "updated_at"}`.
/// `categories` lists the material categories the items cover, so a reader can tell
/// "not collected" from "never synced". The list is replaced as a whole.
fn clean_collected(value: &Value) -> Option<Value> {
    if value.is_null() {
        return Some(Value::Null);
    }
    let items = value.get("items")?.as_array()?;
    if items.len() > MAX_MATERIALS {
        return None;
    }
    let mut ids = BTreeSet::new();
    for id in items {
        let id = id.as_str().filter(|id| valid_material_id(id))?;
        ids.insert(id.to_string());
    }
    let mut categories = BTreeSet::new();
    for category in value.get("categories")?.as_array()? {
        let category = category
            .as_str()
            .filter(|c| COLLECTED_CATEGORIES.contains(c))?;
        categories.insert(category.to_string());
    }
    let source = value
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| COLLECTED_SOURCES.contains(s))
        .unwrap_or("album");
    let updated_at = value
        .get("updated_at")
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(
        json!({ "items": ids, "categories": categories, "source": source, "updated_at": updated_at }),
    )
}

/// Dishes collected in the handbook: `{"items": ["<recipe id>"], "updated_at"}`. Ticked by
/// hand in the workbench or synced from 万象收藏; a record without it reads as null.
fn clean_collected_recipes(value: &Value) -> Option<Value> {
    if value.is_null() {
        return Some(Value::Null);
    }
    let items = value.get("items")?.as_array()?;
    if items.len() > MAX_RECIPES {
        return None;
    }
    let mut ids = BTreeSet::new();
    for id in items {
        let id = id.as_str().filter(|id| valid_recipe_id(id))?;
        ids.insert(id.to_string());
    }
    let updated_at = value
        .get("updated_at")
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(json!({ "items": ids, "updated_at": updated_at }))
}

fn valid_counts(value: &Value) -> Option<Vec<u64>> {
    let counts = value
        .as_array()
        .filter(|c| (1..=MAX_STARS).contains(&c.len()))?;
    counts
        .iter()
        .map(|c| c.as_u64().filter(|n| *n <= MAX_COUNT))
        .collect()
}

/// Hand edits of single materials: `{"<material id>": [count per star] | null}`, where null
/// removes the material. Other materials and the rest of the inventory entry stay as they
/// are; the inventory's source becomes manual.
fn edit_inventory_items(record: &mut Value, changes: &Value, stamp: &str) -> Result<(), String> {
    let changes = changes.as_object().ok_or("库存修改格式无效。")?;
    let mut edits = Vec::with_capacity(changes.len());
    for (id, change) in changes {
        if !valid_material_id(id) {
            return Err("材料编号无效。".into());
        }
        let counts = match change {
            Value::Null => None,
            counts => Some(valid_counts(counts).ok_or("库存数量无效。")?),
        };
        edits.push((id.clone(), counts));
    }
    if record["inventory"].is_null() {
        record["inventory"] =
            clean_inventory(&json!({ "items": {} })).ok_or("料理记录格式无效。")?;
    }
    let inventory = record["inventory"]
        .as_object_mut()
        .ok_or("料理记录格式无效。")?;
    let items = inventory
        .get_mut("items")
        .and_then(Value::as_object_mut)
        .ok_or("料理记录格式无效。")?;
    let edited: BTreeSet<String> = edits.iter().map(|(id, _)| id.clone()).collect();
    for (id, counts) in edits {
        match counts {
            Some(counts) => items.insert(id, json!(counts)),
            None => items.remove(&id),
        };
    }
    if items.len() > MAX_MATERIALS {
        return Err("库存材料过多。".into());
    }
    // A hand-entered count replaces what a partial scan carried over or could not read for it.
    // As in clean_inventory, the fields stay only while they say something, so this reply
    // matches the next read.
    if let Some(carried) = inventory.get_mut("carried").and_then(Value::as_object_mut) {
        carried.retain(|id, _| !edited.contains(id));
        if carried.is_empty() {
            inventory.remove("carried");
            inventory.remove("carried_at");
        }
    }
    if let Some(unread) = inventory
        .get_mut("unread_levels")
        .and_then(Value::as_object_mut)
    {
        unread.retain(|id, _| !edited.contains(id));
        if unread.is_empty() {
            inventory.remove("unread_levels");
        }
    }
    if let Some(unresolved) = inventory
        .get_mut("unresolved")
        .and_then(Value::as_array_mut)
    {
        unresolved.retain(|stack| {
            stack["material"]
                .as_str()
                .is_none_or(|id| !edited.contains(id))
        });
        if unresolved.is_empty() {
            inventory.remove("unresolved");
        }
    }
    inventory.insert("source".into(), json!("manual"));
    inventory.insert("updated_at".into(), json!(stamp));
    Ok(())
}

/// What a backpack scan (扫描背包) found of the ingredients.
pub(crate) struct ScannedIngredients {
    /// `{"<material id>": [count per star]}` of those with at least one stack that was read.
    items: Map<String, Value>,
    /// Stacks of a known material whose count or star level could not be read.
    unresolved: Vec<Value>,
    /// Materials that are certainly not there: their whole tab was read without a doubt.
    gone: Vec<String>,
    /// Materials whose tab had cells that were not recognized: one of those may be them, or more of them.
    doubtful: Vec<String>,
    /// Every tab with ingredients was read that way: this is the whole inventory.
    full: bool,
}

impl ScannedIngredients {
    /// `None` when the value is malformed.
    pub(crate) fn from_value(value: &Value) -> Option<Self> {
        let unresolved = value["unresolved"].as_array().filter(|list| list.len() <= MAX_MATERIALS)?;
        let ids = |name: &str| -> Option<Vec<String>> {
            let list = value[name].as_array().filter(|list| list.len() <= MAX_MATERIALS)?;
            list.iter()
                .map(|id| id.as_str().filter(|id| valid_material_id(id)).map(str::to_string))
                .collect()
        };
        Some(Self {
            items: clean_counts(&value["items"])?,
            unresolved: unresolved
                .iter()
                .map(|stack| clean_unresolved(stack).filter(|stack| stack["material"].is_string()))
                .collect::<Option<_>>()?,
            gone: ids("gone")?,
            doubtful: ids("doubtful")?,
            full: value["full"].as_bool()?,
        })
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
            && self.unresolved.is_empty()
            && self.gone.is_empty()
            && self.doubtful.is_empty()
            && !self.full
    }
}

/// The numbers a scan could neither confirm nor rule out: of its doubtful materials, every star level
/// it read nothing for, and the oldest time one of them was read. As after a stove scan that did not
/// cover the whole list, these are what `carried` is for. The materials it did not see leave `items`.
fn set_aside(inventory: &mut Value, scan: &ScannedIngredients) -> (Map<String, Value>, Option<String>) {
    let mut aside = Map::new();
    let mut oldest: Option<String> = None;
    let levels = |counts: &Value| counts.as_array().map(|c| c.iter().filter_map(Value::as_u64).collect::<Vec<_>>());
    for id in &scan.doubtful {
        let fresh = scan.items.get(id).and_then(levels);
        let mut kept: Vec<u64> = Vec::new();
        for (table, stamp) in [("items", "updated_at"), ("carried", "carried_at")] {
            let Some(counts) = levels(&inventory[table][id.as_str()]) else {
                continue;
            };
            if kept.is_empty() {
                kept = vec![0; counts.len()];
            }
            if kept.len() != counts.len() || fresh.as_ref().is_some_and(|f| f.len() != counts.len()) {
                continue;
            }
            for (level, count) in counts.into_iter().enumerate() {
                if count > 0 && kept[level] == 0 && fresh.as_ref().is_none_or(|f| f[level] == 0) {
                    kept[level] = count;
                    if let Some(at) = inventory[stamp].as_str() {
                        oldest = Some(oldest.map_or(at.to_string(), |old| old.min(at.to_string())));
                    }
                }
            }
        }
        if kept.iter().any(|count| *count > 0) {
            aside.insert(id.clone(), json!(kept));
        }
        for table in ["items", "unread_levels"] {
            if let Some(table) = inventory.get_mut(table).and_then(Value::as_object_mut) {
                table.remove(id);
            }
        }
    }
    (aside, oldest)
}

/// Put what a backpack scan found into the inventory of a backpack that is to be saved
/// (`save_backpack`).
///
/// The materials of tabs it did not look at keep their counts, and what an earlier stove scan said
/// about its coverage stays, unless this scan saw every ingredient. On a tab with cells it did not
/// recognize, what it did not see is no longer a known count, only one from before (`set_aside`).
pub(crate) fn merge_scanned_ingredients(
    root: &Path,
    selected: &str,
    backpack: &mut Backpack,
    scan: &ScannedIngredients,
    stamp: &str,
) -> Result<(), String> {
    if scan.is_empty() {
        return Ok(());
    }
    let own = read_record(&record_path(root, selected))?;
    let (mut record, _) = with_ingredients(own, backpack)?;
    if scan.full || record["inventory"].is_null() {
        record["inventory"] = json!({ "items": scan.items });
        if !scan.full {
            record["inventory"]["coverage"] = json!("partial");
        }
    } else {
        let (aside, since) = set_aside(&mut record["inventory"], scan);
        let unread = scan.unresolved.iter().filter_map(|stack| stack["material"].as_str());
        let mut changes: Map<String, Value> = unread
            .chain(scan.gone.iter().map(String::as_str))
            .map(|id| (id.to_string(), Value::Null))
            .collect();
        changes.extend(scan.items.clone());
        edit_inventory_items(&mut record, &Value::Object(changes), stamp)?;
        let inventory = &mut record["inventory"];
        if !aside.is_empty() {
            let before = inventory["carried_at"].as_str().map(str::to_string);
            inventory["carried_at"] = json!(before.into_iter().chain(since).min());
            let mut carried = inventory["carried"].as_object().cloned().unwrap_or_default();
            carried.extend(aside);
            inventory["carried"] = json!(carried);
        }
        if !scan.doubtful.is_empty() {
            inventory["coverage"] = json!("partial");
        }
    }
    let inventory = &mut record["inventory"];
    if !scan.unresolved.is_empty() {
        let mut stacks = inventory["unresolved"].as_array().cloned().unwrap_or_default();
        stacks.extend(scan.unresolved.iter().cloned());
        inventory["unresolved"] = json!(stacks);
    }
    inventory["source"] = json!("scan");
    inventory["updated_at"] = json!(stamp);
    put_inventory(backpack, inventory)
}

/// The ingredients of one account, or null when none were recorded.
pub(crate) fn read_ingredients(root: &Path, key: &str) -> Result<Value, String> {
    Ok(load_record(root, key)?.0["inventory"].take())
}

/// Write the record's own file, without the inventory: the backpack has it.
fn write_own_record(root: &Path, key: &str, record: &Value) -> Result<(), String> {
    let mut own = record.clone();
    if let Some(own) = own.as_object_mut() {
        own.remove("inventory");
    }
    let bytes = serde_json::to_vec_pretty(&own).map_err(|_| "料理记录编码失败。")?;
    write_atomic(&record_path(root, key), bytes).map_err(|_| "无法保存料理记录。".to_string())
}

/// Save all that was changed in a backpack, or nothing of it when that fails. The caller holds the
/// store lock.
pub(crate) fn save_backpack(
    root: &Path,
    key: &str,
    backpack: &Backpack,
    stamp: &str,
) -> Result<(), String> {
    backpack.save(root, key, stamp)?;
    if backpack.changed().contains(INGREDIENTS) {
        clear_old_inventory(root, key, stamp);
    }
    Ok(())
}

/// The backpack has the ingredients now, so they leave the record's own file, where versions before
/// the backpack kept them. They are saved without this, too: as long as both files have some, only the
/// backpack is asked (`load_record`), so nothing is lost or counted twice, and their next change
/// tries again.
fn clear_old_inventory(root: &Path, key: &str, stamp: &str) {
    let own = read_record(&record_path(root, key));
    let Some(mut record) = own.ok().filter(|record| !record["inventory"].is_null()) else {
        return;
    };
    record["updated_at"] = json!(stamp);
    if let Err(error) = write_own_record(root, key, &record) {
        log::warn!("{error}");
    }
}

/// Tick or untick collected dishes: `{"<recipe id>": true | false}`.
fn edit_collected_recipes(record: &mut Value, changes: &Value, stamp: &str) -> Result<(), String> {
    let changes = changes.as_object().ok_or("图鉴收集修改格式无效。")?;
    let mut ids: BTreeSet<String> = record["collected_recipes"]["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    for (id, collected) in changes {
        if !valid_recipe_id(id) {
            return Err("菜谱编号无效。".into());
        }
        match collected.as_bool().ok_or("图鉴收集修改格式无效。")? {
            true => ids.insert(id.clone()),
            false => ids.remove(id),
        };
    }
    if ids.len() > MAX_RECIPES {
        return Err("料理记录条目过多。".into());
    }
    record["collected_recipes"] = json!({ "items": ids, "updated_at": stamp });
    Ok(())
}

fn clean_level(value: &Value) -> Result<Value, String> {
    match value {
        Value::Null => Ok(Value::Null),
        level => level
            .as_u64()
            .filter(|l| (1..=MAX_COOKING_LEVEL).contains(l))
            .map(|l| json!(l))
            .ok_or_else(|| "烹饪等级无效。".to_string()),
    }
}

/// Read a record's own file, refusing (rather than silently replacing) one in an unknown
/// format. Its `inventory` is set only in a file written before the ingredients moved into
/// the backpack.
fn read_record(path: &Path) -> Result<Value, String> {
    let Some(value) = read_json(path)? else {
        return Ok(empty_record());
    };
    let invalid = || "料理记录格式无效。".to_string();
    if value.get("schema_version").and_then(Value::as_u64) != Some(SCHEMA_VERSION) {
        return Err(invalid());
    }
    let level =
        clean_level(value.get("cooking_level").unwrap_or(&Value::Null)).map_err(|_| invalid())?;
    let recipes = value
        .get("recipes")
        .and_then(Value::as_object)
        .ok_or_else(invalid)?;
    // A broken recipe entry is left out rather than refusing the file: a recipe without an entry
    // reads as never recorded (the workbench infers it from the level and the handbook, or shows
    // it as unconfirmed), so this costs only that recipe and claims nothing false, and the next
    // write drops it. The inventory and the collected list are refused whole instead: a material
    // left out of them would read as none owned or not collected.
    let mut clean = Map::new();
    for (id, entry) in recipes {
        if valid_recipe_id(id) {
            if let Some(entry) = clean_entry(entry) {
                clean.insert(id.clone(), entry);
            }
        }
    }
    let inventory =
        clean_inventory(value.get("inventory").unwrap_or(&Value::Null)).ok_or_else(invalid)?;
    let collected =
        clean_collected(value.get("collected").unwrap_or(&Value::Null)).ok_or_else(invalid)?;
    let collected_recipes =
        clean_collected_recipes(value.get("collected_recipes").unwrap_or(&Value::Null))
            .ok_or_else(invalid)?;
    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "cooking_level": level,
        "recipes": clean,
        "inventory": inventory,
        "collected": collected,
        "collected_recipes": collected_recipes,
        "updated_at": value.get("updated_at").and_then(Value::as_str),
    }))
}

/// Put the inventory into a backpack that is to be saved, the way the next read gives it. What that
/// would refuse is refused here, so nothing is saved that cannot be read again.
fn put_inventory(backpack: &mut Backpack, inventory: &mut Value) -> Result<(), String> {
    *inventory = clean_inventory(inventory).ok_or("库存格式无效。")?;
    backpack.set(INGREDIENTS, inventory.clone());
    Ok(())
}

/// One account's record with its ingredients from the backpack, and whether its own file still
/// holds them (the next write moves them out). The own file is read first: a write that moves
/// them fills the backpack before it drops them there, so a read in between finds them in one
/// of the two.
fn load_record(root: &Path, key: &str) -> Result<(Value, bool), String> {
    let own = read_record(&record_path(root, key))?;
    with_ingredients(own, &read_backpack(root, key)?)
}

/// `load_record` with both files read already.
fn with_ingredients(mut record: Value, backpack: &Backpack) -> Result<(Value, bool), String> {
    let moving = !record["inventory"].is_null();
    if let Some(section) = backpack.sections.get(INGREDIENTS) {
        record["inventory"] = clean_inventory(section).ok_or("背包记录格式无效。")?;
        let own = record["updated_at"].as_str();
        let latest = own.max(backpack.updated_at.as_deref());
        record["updated_at"] = json!(latest);
    }
    Ok((record, moving))
}

pub(crate) fn active_key(root: &Path) -> Option<String> {
    let from_index = read_json(&root.join("config/accounts/index.json"))
        .ok()
        .flatten()
        .and_then(|index| {
            index["active_game_account"]
                .as_str()
                .map(normalize_account_key)
        });
    let from_state = || {
        read_json(&root.join("config/account_state.json"))
            .ok()
            .flatten()
            .and_then(|state| state["current_uid"].as_str().map(normalize_account_key))
    };
    from_index
        .filter(|key| key.starts_with("CN:"))
        .or_else(|| from_state().filter(|key| key.starts_with("CN:")))
}

fn uid_files(dir: &Path) -> impl Iterator<Item = String> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|v| v.to_str()) != Some("json") {
                return None;
            }
            let key = format!("CN:{}", path.file_stem()?.to_str()?);
            valid_account_key(&key).then_some(key)
        })
}

/// Known accounts: the active one first, then other UIDs, then the default record.
fn accounts(root: &Path, active: Option<&str>) -> Vec<String> {
    let mut uids: BTreeSet<String> = uid_files(&root.join("config/accounts/CN")).collect();
    uids.extend(uid_files(&cuisine_dir(root).join("CN")));
    uids.extend(uid_files(&backpack_dir(root).join("CN")));
    uids.extend(active.map(str::to_string));
    let mut keys: Vec<String> = active.map(str::to_string).into_iter().collect();
    keys.extend(uids.into_iter().filter(|key| Some(key.as_str()) != active));
    if keys.is_empty()
        || record_path(root, "default").is_file()
        || backpack_path(root, "default").is_file()
    {
        keys.push("default".to_string());
    }
    keys
}

/// The known accounts plus the selected one, which may have no file yet.
fn listed_accounts(root: &Path, active: Option<&str>, selected: &str) -> Vec<String> {
    let mut keys = accounts(root, active);
    if !keys.iter().any(|key| key == selected) {
        keys.push(selected.to_string());
    }
    keys
}

pub(crate) fn select_key(
    root: &Path,
    requested: Option<&str>,
) -> Result<(String, Option<String>), String> {
    let active = active_key(root);
    let selected = match requested.map(str::trim).filter(|k| !k.is_empty()) {
        Some(key) if key == "default" || valid_account_key(key) => key.to_string(),
        Some(_) => return Err("账号 UID 无效。".into()),
        None => accounts(root, active.as_deref())
            .into_iter()
            .next()
            .unwrap_or_else(|| "default".to_string()),
    };
    Ok((selected, active))
}

fn response(selected: &str, active: Option<&str>, keys: &[String], record: Value) -> Value {
    let accounts: Vec<Value> = keys
        .iter()
        .map(|key| json!({ "key": key, "uid": key.strip_prefix("CN:"), "is_active": Some(key.as_str()) == active }))
        .collect();
    json!({ "selected_key": selected, "active_key": active, "accounts": accounts, "record": record })
}

/// Hold `config/cuisine/store.lock` (creating the folder) until the returned file is dropped.
pub(crate) fn lock_store(root: &Path) -> Result<std::fs::File, String> {
    let dir = cuisine_dir(root);
    std::fs::create_dir_all(&dir).map_err(|_| "无法创建料理记录目录。")?;
    lock_file(&dir.join("store.lock"), "料理记录")
}

pub(crate) fn read_cuisine_record_in(
    root: &Path,
    account_key: Option<&str>,
) -> Result<Value, String> {
    let (selected, active) = select_key(root, account_key)?;
    let (record, _) = load_record(root, &selected)?;
    let keys = listed_accounts(root, active.as_deref(), &selected);
    Ok(response(&selected, active.as_deref(), &keys, record))
}

/// Apply `{"cooking_level"?: n|null, "recipes"?: {id: entry|null}, "inventory"?: {...}|null,
/// "collected"?: {...}|null, "inventory_items"?: {material id: [count per star]|null},
/// "collected_recipes"?: {recipe id: bool}}` to one account's record. The inventory and the
/// collected list are each replaced as a whole; `inventory_items` and `collected_recipes`
/// change one entry at a time (hand edits in the workbench). The inventory is saved to the
/// backpack and the rest to the record's own file; only the files that change are written.
pub(crate) fn update_cuisine_record_in(
    root: &Path,
    account_key: Option<&str>,
    patch: &Value,
) -> Result<Value, String> {
    let patch = patch.as_object().ok_or("料理记录修改格式无效。")?;
    if patch.keys().any(|key| {
        ![
            "cooking_level",
            "recipes",
            "inventory",
            "collected",
            "inventory_items",
            "collected_recipes",
        ]
        .contains(&key.as_str())
    }) {
        return Err("料理记录修改格式无效。".into());
    }
    let (selected, active) = select_key(root, account_key)?;
    let _lock = lock_store(root)?;

    let (mut record, moving) = load_record(root, &selected)?;
    let stamp = now();
    if let Some(level) = patch.get("cooking_level") {
        record["cooking_level"] = clean_level(level)?;
    }
    if let Some(changes) = patch.get("recipes") {
        let changes = changes.as_object().ok_or("料理记录修改格式无效。")?;
        let recipes = record["recipes"]
            .as_object_mut()
            .ok_or("料理记录格式无效。")?;
        for (id, change) in changes {
            if !valid_recipe_id(id) {
                return Err("菜谱编号无效。".into());
            }
            if change.is_null() {
                recipes.remove(id);
                continue;
            }
            let mut entry = clean_entry(change).ok_or("菜谱状态无效。")?;
            entry["updated_at"] = json!(stamp);
            recipes.insert(id.clone(), entry);
        }
        if recipes.len() > MAX_RECIPES {
            return Err("料理记录条目过多。".into());
        }
    }
    if let Some(inventory) = patch.get("inventory") {
        let mut inventory = clean_inventory(inventory).ok_or("库存格式无效。")?;
        if inventory.is_object() && inventory["updated_at"].is_null() {
            inventory["updated_at"] = json!(stamp);
        }
        record["inventory"] = inventory;
    }
    if let Some(collected) = patch.get("collected") {
        let mut collected = clean_collected(collected).ok_or("已收集食材格式无效。")?;
        if collected.is_object() && collected["updated_at"].is_null() {
            collected["updated_at"] = json!(stamp);
        }
        record["collected"] = collected;
    }
    if let Some(changes) = patch.get("inventory_items") {
        edit_inventory_items(&mut record, changes, &stamp)?;
    }
    if let Some(changes) = patch.get("collected_recipes") {
        edit_collected_recipes(&mut record, changes, &stamp)?;
    }
    record["updated_at"] = json!(stamp);
    let is_inventory = |key: &String| key == "inventory" || key == "inventory_items";
    if moving || patch.keys().any(is_inventory) {
        write_section(root, &selected, INGREDIENTS, &record["inventory"], &stamp)?;
    }
    if !patch.keys().all(is_inventory) {
        write_own_record(root, &selected, &record)?;
    } else if moving {
        clear_old_inventory(root, &selected, &stamp);
    }
    // Listed after the write, as the next read lists them: the first file of an account can
    // make the placeholder default record drop out of the list.
    let keys = listed_accounts(root, active.as_deref(), &selected);
    Ok(response(&selected, active.as_deref(), &keys, record))
}

/// One account's cooking record plus the accounts the client can switch to.
pub async fn get_cuisine_record(account_key: Option<String>) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    tokio::task::spawn_blocking(move || read_cuisine_record_in(&root, account_key.as_deref()))
        .await
        .map_err(|error| error.to_string())?
}

/// Apply a patch, then call `notify` so other clients reload.
pub async fn update_cuisine_record(
    notify: impl FnOnce(),
    account_key: Option<String>,
    patch: Value,
) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    let result = tokio::task::spawn_blocking(move || {
        update_cuisine_record_in(&root, account_key.as_deref(), &patch)
    })
    .await
    .map_err(|error| error.to_string())??;
    notify();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch app data folder, removed when the test ends, also when it fails.
    struct TempRoot(PathBuf);

    impl std::ops::Deref for TempRoot {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_root(label: &str) -> TempRoot {
        let dir = crate::make_temp_root(label);
        std::fs::create_dir_all(dir.join("config")).unwrap();
        TempRoot(dir)
    }

    #[test]
    fn default_record_until_an_account_is_known() {
        let root = temp_root("default");
        let value = read_cuisine_record_in(&root, None).unwrap();
        assert_eq!(value["selected_key"], "default");
        assert_eq!(value["record"]["cooking_level"], Value::Null);
        assert_eq!(
            value["accounts"],
            json!([{ "key": "default", "uid": null, "is_active": false }])
        );
    }

    #[test]
    fn edits_go_to_the_active_account_file() {
        let root = temp_root("active");
        std::fs::create_dir_all(root.join("config/accounts")).unwrap();
        std::fs::write(
            root.join("config/accounts/index.json"),
            r#"{"active_game_account":"CN:123"}"#,
        )
        .unwrap();
        let patch = json!({
            "cooking_level": 5,
            "recipes": { "dish_a": { "state": "unlocked", "proficiency": 4 }, "dish_b": { "state": "unlocked" } },
        });
        let value = update_cuisine_record_in(&root, None, &patch).unwrap();
        assert_eq!(value["selected_key"], "CN:123");
        assert_eq!(value["record"]["recipes"]["dish_a"]["proficiency"], 4);
        assert_eq!(value["record"]["recipes"]["dish_b"]["source"], "manual");
        let saved = read_json(&root.join("config/cuisine/CN/123.json"))
            .unwrap()
            .unwrap();
        assert_eq!(saved["cooking_level"], 5);

        let value =
            update_cuisine_record_in(&root, None, &json!({ "recipes": { "dish_b": null } }))
                .unwrap();
        assert!(value["record"]["recipes"].get("dish_b").is_none());
        assert_eq!(value["record"]["cooking_level"], 5);
        assert!(!root.join("config/cuisine/default.json").exists());
    }

    #[test]
    fn accounts_are_kept_apart() {
        let root = temp_root("apart");
        update_cuisine_record_in(&root, Some("CN:1"), &json!({ "cooking_level": 3 })).unwrap();
        update_cuisine_record_in(&root, Some("CN:2"), &json!({ "cooking_level": 7 })).unwrap();
        assert_eq!(
            read_cuisine_record_in(&root, Some("CN:1")).unwrap()["record"]["cooking_level"],
            3
        );
        let other = read_cuisine_record_in(&root, Some("CN:2")).unwrap();
        assert_eq!(other["record"]["cooking_level"], 7);
        let keys: Vec<&str> = other["accounts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, ["CN:1", "CN:2"]);
    }

    #[test]
    fn rejects_bad_patches_and_keeps_the_file() {
        let root = temp_root("bad");
        update_cuisine_record_in(&root, Some("CN:9"), &json!({ "cooking_level": 2 })).unwrap();
        for patch in [
            json!({ "cooking_level": 0 }),
            json!({ "recipes": { "dish": { "state": "eaten" } } }),
            json!({ "recipes": { "dish": { "state": "locked", "proficiency": 2 } } }),
            json!({ "recipes": { "dish": { "state": "unlocked", "proficiency": 5 } } }),
            json!({ "recipes": { "dish": { "state": "mastered" } } }),
            json!({ "recipes": { "": { "state": "locked" } } }),
            json!({ "inventory": { "items": { "41001": [1, 2, 3, 4] } } }),
            json!({ "inventory": { "items": { "fish": [1] } } }),
            json!({ "stock": {} }),
        ] {
            assert!(
                update_cuisine_record_in(&root, Some("CN:9"), &patch).is_err(),
                "{patch}"
            );
        }
        assert!(update_cuisine_record_in(&root, Some("9"), &json!({})).is_err());
        assert_eq!(
            read_cuisine_record_in(&root, Some("CN:9")).unwrap()["record"]["cooking_level"],
            2
        );
    }

    #[test]
    fn to_master_is_tier_zero_of_an_unlocked_recipe() {
        let root = temp_root("tier-zero");
        let patch =
            json!({ "recipes": { "和煦花果茶": { "state": "unlocked", "proficiency": 0 } } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &patch).unwrap();
        assert_eq!(
            value["record"]["recipes"]["和煦花果茶"]["proficiency"],
            json!(0)
        );
        for bad in [
            json!({ "recipes": { "和煦花果茶": { "state": "locked", "proficiency": 0 } } }),
            json!({ "recipes": { "和煦花果茶": { "state": "unlocked", "proficiency": 5 } } }),
        ] {
            assert!(update_cuisine_record_in(&root, Some("CN:5"), &bad).is_err());
        }
    }

    #[test]
    fn collected_list_is_replaced_and_survives_other_edits() {
        let root = temp_root("collected");
        let patch = json!({ "collected": { "items": ["41002", "30001", "41002"], "categories": ["aquatic", "crop"] } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &patch).unwrap();
        let collected = &value["record"]["collected"];
        assert_eq!(collected["items"], json!(["30001", "41002"]));
        assert_eq!(collected["categories"], json!(["aquatic", "crop"]));
        assert_eq!(collected["source"], "album");
        assert!(collected["updated_at"].is_string());
        // A recipe edit keeps the list; old files without it read as null.
        let value =
            update_cuisine_record_in(&root, Some("CN:5"), &json!({ "cooking_level": 4 })).unwrap();
        assert_eq!(
            value["record"]["collected"]["items"],
            json!(["30001", "41002"])
        );
        assert!(
            read_cuisine_record_in(&root, Some("CN:6")).unwrap()["record"]["collected"].is_null()
        );
        for bad in [
            json!({ "collected": { "items": ["fish"], "categories": [] } }),
            json!({ "collected": { "items": [], "categories": ["land"] } }),
            json!({ "collected": { "items": [41002], "categories": [] } }),
        ] {
            assert!(update_cuisine_record_in(&root, Some("CN:5"), &bad).is_err());
        }
    }

    #[test]
    fn inventory_is_replaced_as_a_whole() {
        let root = temp_root("inventory");
        let patch = json!({ "inventory": { "items": { "41001": [3, 0, 1], "30161": [12] }, "source": "scan" } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &patch).unwrap();
        let inventory = &value["record"]["inventory"];
        assert_eq!(inventory["items"]["41001"], json!([3, 0, 1]));
        assert_eq!(inventory["source"], "scan");
        assert!(inventory["updated_at"].is_string());
        let value = update_cuisine_record_in(
            &root,
            Some("CN:5"),
            &json!({ "inventory": { "items": { "30161": [2] } } }),
        )
        .unwrap();
        assert!(value["record"]["inventory"]["items"].get("41001").is_none());
        let value =
            update_cuisine_record_in(&root, Some("CN:5"), &json!({ "inventory": null })).unwrap();
        assert!(value["record"]["inventory"].is_null());
    }

    #[test]
    fn hand_edits_change_one_material_and_keep_the_rest() {
        let root = temp_root("inventory-edit");
        let scan = json!({ "inventory": { "items": { "41001": [3, 0, 1], "30161": [12] }, "source": "scan" } });
        update_cuisine_record_in(&root, Some("CN:5"), &scan).unwrap();
        let patch =
            json!({ "inventory_items": { "41001": [3, 2, 1], "30161": null, "41002": [0, 0, 4] } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &patch).unwrap();
        let inventory = &value["record"]["inventory"];
        assert_eq!(inventory["items"]["41001"], json!([3, 2, 1]));
        assert_eq!(inventory["items"]["41002"], json!([0, 0, 4]));
        assert!(inventory["items"].get("30161").is_none());
        assert_eq!(inventory["source"], "manual");
        assert!(inventory["updated_at"].is_string());
        // The other account and the recipes are untouched.
        assert!(
            read_cuisine_record_in(&root, Some("CN:6")).unwrap()["record"]["inventory"].is_null()
        );
        // A record without inventory gets one from the first edit.
        let value = update_cuisine_record_in(
            &root,
            Some("CN:6"),
            &json!({ "inventory_items": { "30161": [7] } }),
        )
        .unwrap();
        assert_eq!(
            value["record"]["inventory"]["items"],
            json!({ "30161": [7] })
        );
        assert_eq!(value["record"]["inventory"]["source"], "manual");
        for bad in [
            json!({ "inventory_items": { "fish": [1] } }),
            json!({ "inventory_items": { "41001": [] } }),
            json!({ "inventory_items": { "41001": [1, 2, 3, 4] } }),
            json!({ "inventory_items": { "41001": [-1] } }),
            json!({ "inventory_items": { "41001": [1_000_000] } }),
            json!({ "inventory_items": [] }),
        ] {
            assert!(
                update_cuisine_record_in(&root, Some("CN:5"), &bad).is_err(),
                "{bad}"
            );
        }
        let kept = read_cuisine_record_in(&root, Some("CN:5")).unwrap();
        assert_eq!(
            kept["record"]["inventory"]["items"]["41001"],
            json!([3, 2, 1])
        );
    }

    #[test]
    fn collected_recipes_are_ticked_one_by_one_per_account() {
        let root = temp_root("collected-recipes");
        assert!(
            read_cuisine_record_in(&root, Some("CN:5")).unwrap()["record"]["collected_recipes"]
                .is_null()
        );
        let patch = json!({ "collected_recipes": { "海鲜大铺面": true, "绵绵麦奶": true } });
        update_cuisine_record_in(&root, Some("CN:5"), &patch).unwrap();
        let value = update_cuisine_record_in(
            &root,
            Some("CN:5"),
            &json!({ "collected_recipes": { "绵绵麦奶": false, "时鱼汤": true } }),
        )
        .unwrap();
        let collected = &value["record"]["collected_recipes"];
        assert_eq!(collected["items"], json!(["时鱼汤", "海鲜大铺面"]));
        assert!(collected["updated_at"].is_string());
        // Unticking everything keeps an empty list, which is not the same as "never recorded".
        let value = update_cuisine_record_in(
            &root,
            Some("CN:5"),
            &json!({ "collected_recipes": { "时鱼汤": false, "海鲜大铺面": false } }),
        )
        .unwrap();
        assert_eq!(value["record"]["collected_recipes"]["items"], json!([]));
        assert!(
            read_cuisine_record_in(&root, Some("CN:6")).unwrap()["record"]["collected_recipes"]
                .is_null()
        );
        // Other edits keep the list.
        update_cuisine_record_in(
            &root,
            Some("CN:6"),
            &json!({ "collected_recipes": { "时鱼汤": true } }),
        )
        .unwrap();
        let value =
            update_cuisine_record_in(&root, Some("CN:6"), &json!({ "cooking_level": 3 })).unwrap();
        assert_eq!(
            value["record"]["collected_recipes"]["items"],
            json!(["时鱼汤"])
        );
        for bad in [
            json!({ "collected_recipes": { "": true } }),
            json!({ "collected_recipes": { "时鱼汤": 1 } }),
            json!({ "collected_recipes": ["时鱼汤"] }),
        ] {
            assert!(
                update_cuisine_record_in(&root, Some("CN:6"), &bad).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn old_records_without_the_new_fields_still_read() {
        let root = temp_root("old-format");
        std::fs::create_dir_all(root.join("config/cuisine/CN")).unwrap();
        std::fs::write(
            root.join("config/cuisine/CN/123456.json"),
            r#"{"schema_version":1,"cooking_level":4,"recipes":{},"inventory":null,"updated_at":null}"#,
        )
        .unwrap();
        let value = read_cuisine_record_in(&root, Some("CN:123456")).unwrap();
        assert_eq!(value["record"]["cooking_level"], 4);
        assert!(value["record"]["collected"].is_null());
        assert!(value["record"]["collected_recipes"].is_null());
    }

    #[test]
    fn picker_coverage_survives_round_trips_until_the_row_is_edited() {
        let mut inventory = json!({
            "coverage": "partial",
            "items": { "41002": [34, 0, 0] },
            "unread_levels": { "41002": [2, 3] }
        });
        let mut record = json!({ "inventory": clean_inventory(&inventory).unwrap() });
        assert_eq!(record["inventory"]["unread_levels"]["41002"], json!([2, 3]));
        edit_inventory_items(&mut record, &json!({ "41002": [34, 0, 9] }), "now").unwrap();
        assert!(record["inventory"].get("unread_levels").is_none());
        for invalid in [json!([1]), json!([0]), json!([2, 2]), json!([4])] {
            inventory["unread_levels"]["41002"] = invalid;
            assert!(clean_inventory(&inventory).is_none());
        }
    }

    #[test]
    fn a_hand_edit_replaces_what_a_partial_scan_carried_or_missed_for_it() {
        let root = temp_root("inventory-edit-partial");
        let scan = json!({ "inventory": {
            "items": { "41001": [0, 4, 0] },
            "source": "scan",
            "unresolved": [
                { "rank": 0, "stars": 3, "count": null, "material": "41001" },
                { "rank": 1, "stars": 2, "count": null },
            ],
            "coverage": "partial",
            "carried": { "41001": [3, 0, 1], "30161": [12] },
            "carried_at": "2026-12-01T08:00:00Z",
        } });
        update_cuisine_record_in(&root, Some("CN:5"), &scan).unwrap();
        let value = update_cuisine_record_in(
            &root,
            Some("CN:5"),
            &json!({ "inventory_items": { "41001": [1, 4, 2] } }),
        )
        .unwrap();
        let inventory = &value["record"]["inventory"];
        assert_eq!(inventory["items"]["41001"], json!([1, 4, 2]));
        assert!(inventory["carried"].get("41001").is_none());
        assert_eq!(inventory["carried"]["30161"], json!([12]));
        assert_eq!(
            inventory["unresolved"],
            json!([{ "rank": 1, "stars": 2, "count": null }])
        );
        assert_eq!(inventory["coverage"], "partial");
    }

    #[test]
    fn inventory_keeps_unread_stacks_and_partial_coverage() {
        let root = temp_root("inventory-partial");
        let patch = json!({ "inventory": {
            "items": { "41001": [0, 4, 0] },
            "source": "scan",
            "unresolved": [
                { "rank": 1, "stars": 2, "count": null },
                { "rank": null, "stars": 0, "count": null },
                { "rank": 0, "stars": 3, "count": null, "material": "41001" },
                { "rank": 2, "stars": 0, "count": 5, "name": "怪鱼" },
            ],
            "coverage": "partial",
            "carried": { "41001": [3, 0, 1], "30161": [12] },
            "carried_at": "2026-12-01T08:00:00Z",
        } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &patch).unwrap();
        let inventory = &value["record"]["inventory"];
        assert_eq!(
            inventory["unresolved"][0],
            json!({ "rank": 1, "stars": 2, "count": null })
        );
        assert_eq!(inventory["unresolved"][1]["rank"], Value::Null);
        assert_eq!(inventory["unresolved"][2]["material"], "41001");
        assert_eq!(inventory["unresolved"][3]["name"], "怪鱼");
        assert_eq!(inventory["coverage"], "partial");
        assert_eq!(inventory["carried"]["30161"], json!([12]));
        assert_eq!(inventory["carried_at"], "2026-12-01T08:00:00Z");
        // The fields survive other edits and a read from disk.
        update_cuisine_record_in(&root, Some("CN:5"), &json!({ "cooking_level": 3 })).unwrap();
        let read = read_cuisine_record_in(&root, Some("CN:5")).unwrap();
        assert_eq!(&read["record"]["inventory"], inventory);
        // Carried counts mean nothing in a complete inventory.
        let full = json!({ "inventory": { "items": {}, "coverage": "full", "carried": { "30161": [1] } } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &full).unwrap();
        assert_eq!(
            value["record"]["inventory"]
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>(),
            ["items", "source", "updated_at"]
        );
        for bad in [
            json!({ "inventory": { "items": {}, "coverage": "most" } }),
            json!({ "inventory": { "items": {}, "unresolved": [{ "rank": 4, "stars": 0 }] } }),
            json!({ "inventory": { "items": {}, "unresolved": [{ "rank": 0, "stars": 4 }] } }),
            json!({ "inventory": { "items": {}, "unresolved": [{ "rank": 0, "material": "fish" }] } }),
            json!({ "inventory": { "items": {}, "unresolved": [{ "rank": 0, "name": "" }] } }),
            json!({ "inventory": { "items": {}, "unresolved": {} } }),
            json!({ "inventory": { "items": {}, "coverage": "partial", "carried": { "x": [1] } } }),
        ] {
            assert!(
                update_cuisine_record_in(&root, Some("CN:5"), &bad).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn old_inventory_without_the_new_fields_reads_unchanged() {
        let root = temp_root("inventory-old");
        std::fs::create_dir_all(root.join("config/cuisine")).unwrap();
        let old = json!({
            "schema_version": 1, "cooking_level": null, "recipes": {}, "collected": null, "updated_at": null,
            "inventory": { "items": { "41001": [1, 2, 3] }, "source": "scan", "updated_at": "2026-12-01T08:00:00Z" },
        });
        std::fs::write(root.join("config/cuisine/default.json"), old.to_string()).unwrap();
        let value = read_cuisine_record_in(&root, Some("default")).unwrap();
        assert_eq!(value["record"]["inventory"], old["inventory"]);
    }

    #[test]
    fn unknown_file_format_is_reported_not_overwritten() {
        let root = temp_root("format");
        std::fs::create_dir_all(root.join("config/cuisine")).unwrap();
        std::fs::write(
            root.join("config/cuisine/default.json"),
            r#"{"schema_version":2}"#,
        )
        .unwrap();
        assert!(read_cuisine_record_in(&root, Some("default")).is_err());
        assert!(
            update_cuisine_record_in(&root, Some("default"), &json!({ "cooking_level": 1 }))
                .is_err()
        );
        let raw = std::fs::read_to_string(root.join("config/cuisine/default.json")).unwrap();
        assert_eq!(raw, r#"{"schema_version":2}"#);
    }

    /// What an update returns is what the next read of that account gives.
    fn assert_round_trip(root: &Path, key: &str, value: &Value) {
        assert_eq!(&read_cuisine_record_in(root, Some(key)).unwrap(), value);
    }

    fn inventory_keys(value: &Value) -> Vec<String> {
        value["record"]["inventory"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect()
    }

    #[test]
    fn a_hand_edit_drops_the_partial_scan_fields_it_empties() {
        let root = temp_root("inventory-edit-emptied");
        let scan = json!({ "inventory": {
            "items": { "41001": [0, 4, 0] },
            "source": "scan",
            "unresolved": [{ "rank": 0, "stars": 3, "count": null, "material": "41001" }],
            "coverage": "partial",
            "carried": { "41001": [3, 0, 1], "30161": [12] },
            "carried_at": "2026-12-01T08:00:00Z",
        } });
        update_cuisine_record_in(&root, Some("CN:5"), &scan).unwrap();
        // The last unread stack goes with its key; the carried count of another material stays.
        let value = update_cuisine_record_in(
            &root,
            Some("CN:5"),
            &json!({ "inventory_items": { "41001": [1, 4, 2] } }),
        )
        .unwrap();
        assert_eq!(
            inventory_keys(&value),
            [
                "carried",
                "carried_at",
                "coverage",
                "items",
                "source",
                "updated_at"
            ]
        );
        assert_eq!(
            value["record"]["inventory"]["carried_at"],
            "2026-12-01T08:00:00Z"
        );
        assert_round_trip(&root, "CN:5", &value);
        // The last carried count goes with its time. The scan still did not cover the list.
        let value = update_cuisine_record_in(
            &root,
            Some("CN:5"),
            &json!({ "inventory_items": { "30161": null } }),
        )
        .unwrap();
        assert_eq!(
            inventory_keys(&value),
            ["coverage", "items", "source", "updated_at"]
        );
        let saved = read_json(&backpack_path(&root, "CN:5")).unwrap().unwrap();
        assert_eq!(
            saved["sections"][INGREDIENTS],
            value["record"]["inventory"]
        );
        assert_round_trip(&root, "CN:5", &value);
    }

    /// A record written before the backpack, with its ingredients in the own file.
    fn old_record(root: &Path, uid: &str) -> (PathBuf, Value) {
        let path = record_path(root, &format!("CN:{uid}"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let old = json!({
            "schema_version": 1, "cooking_level": 4, "recipes": {},
            "inventory": { "items": { "41001": [1, 0, 2] }, "source": "scan", "updated_at": "2026-12-01T08:00:00Z" },
            "collected": null, "collected_recipes": null, "updated_at": "2026-12-01T08:00:00Z",
        });
        std::fs::write(&path, old.to_string()).unwrap();
        (path, old["inventory"].clone())
    }

    #[test]
    fn old_ingredients_move_to_the_backpack_with_the_first_write() {
        let root = temp_root("backpack-move");
        let (path, inventory) = old_record(&root, "5");
        let value = read_cuisine_record_in(&root, Some("CN:5")).unwrap();
        assert_eq!(value["record"]["inventory"], inventory);
        assert!(!backpack_path(&root, "CN:5").exists());
        // A write that is not about them moves them too.
        let value =
            update_cuisine_record_in(&root, Some("CN:5"), &json!({ "cooking_level": 5 })).unwrap();
        assert_eq!(value["record"]["inventory"], inventory);
        assert_eq!(
            read_backpack(&root, "CN:5").unwrap().sections[INGREDIENTS],
            inventory
        );
        let own = read_json(&path).unwrap().unwrap();
        assert!(own.get("inventory").is_none());
        assert_eq!(own["cooking_level"], 5);
        assert_round_trip(&root, "CN:5", &value);
        // Removed ingredients stay removed: nothing is left in the old place to come back.
        update_cuisine_record_in(&root, Some("CN:5"), &json!({ "inventory": null })).unwrap();
        let value = read_cuisine_record_in(&root, Some("CN:5")).unwrap();
        assert!(value["record"]["inventory"].is_null());
    }

    #[test]
    fn the_backpack_wins_over_ingredients_left_in_the_old_place() {
        // A move cut short after its first half: the backpack is written, the own file not yet.
        let root = temp_root("backpack-cut-short");
        let (path, _) = old_record(&root, "5");
        let newer = json!({ "items": { "41001": [9] }, "source": "scan", "updated_at": null });
        write_section(&root, "CN:5", INGREDIENTS, &newer, "2026-12-02T00:00:00Z").unwrap();
        let value = read_cuisine_record_in(&root, Some("CN:5")).unwrap();
        assert_eq!(value["record"]["inventory"], newer);
        assert_eq!(value["record"]["updated_at"], "2026-12-02T00:00:00Z");
        let value =
            update_cuisine_record_in(&root, Some("CN:5"), &json!({ "cooking_level": 5 })).unwrap();
        assert_eq!(value["record"]["inventory"], newer);
        let own = read_json(&path).unwrap().unwrap();
        assert!(own.get("inventory").is_none());
    }

    #[cfg(windows)]
    #[test]
    fn a_count_is_saved_although_its_old_place_cannot_be_cleared() {
        let root = temp_root("backpack-old-held");
        let (path, _) = old_record(&root, "5");
        let held = crate::hold(&path);
        let edit = json!({ "inventory_items": { "30161": [7] } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &edit).unwrap();
        let items = json!({ "30161": [7], "41001": [1, 0, 2] });
        assert_eq!(value["record"]["inventory"]["items"], items);
        assert_round_trip(&root, "CN:5", &value);
        // A level is in that file itself, so it is not saved.
        let level = json!({ "cooking_level": 5 });
        assert!(update_cuisine_record_in(&root, Some("CN:5"), &level).is_err());
        let kept = read_cuisine_record_in(&root, Some("CN:5")).unwrap()["record"].clone();
        assert_eq!((&kept["inventory"]["items"], &kept["cooking_level"]), (&items, &json!(4)));
        drop(held);
        let value = update_cuisine_record_in(&root, Some("CN:5"), &level).unwrap();
        assert_eq!(value["record"]["inventory"]["items"], items);
        assert!(read_json(&path).unwrap().unwrap().get("inventory").is_none());
    }

    #[test]
    fn only_the_file_that_changes_is_written() {
        let root = temp_root("backpack-apart");
        let edit = json!({ "inventory_items": { "41001": [1, 0, 0] } });
        let value = update_cuisine_record_in(&root, Some("CN:5"), &edit).unwrap();
        assert!(!record_path(&root, "CN:5").exists());
        assert_round_trip(&root, "CN:5", &value);
        // The account is known by its backpack alone.
        assert_eq!(accounts(&root, None), ["CN:5"]);
        update_cuisine_record_in(&root, Some("CN:6"), &json!({ "cooking_level": 5 })).unwrap();
        assert!(!backpack_path(&root, "CN:6").exists());
        // Other sections stay as they are.
        let furniture = json!({ "items": { "1": [2] } });
        write_section(&root, "CN:5", "furniture", &furniture, "stamp").unwrap();
        update_cuisine_record_in(&root, Some("CN:5"), &edit).unwrap();
        let sections = read_backpack(&root, "CN:5").unwrap().sections;
        assert_eq!(sections["furniture"], furniture);
        assert_eq!(sections[INGREDIENTS]["items"]["41001"], json!([1, 0, 0]));
    }

    #[test]
    fn a_backpack_in_an_unknown_format_is_refused_and_kept() {
        let root = temp_root("backpack-unknown");
        let path = backpack_path(&root, "CN:5");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        for text in [
            r#"{"schema_version":9,"sections":{}}"#,
            r#"{"schema_version":1}"#,
            r#"{"schema_version":1,"sections":{"ingredients":{"items":{"fish":[1]}}}}"#,
            "[]",
        ] {
            std::fs::write(&path, text).unwrap();
            assert!(read_cuisine_record_in(&root, Some("CN:5")).is_err(), "{text}");
            let edit = json!({ "inventory_items": { "41001": [1] } });
            assert!(update_cuisine_record_in(&root, Some("CN:5"), &edit).is_err());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        }
    }

    #[test]
    fn unread_stacks_must_be_objects() {
        let root = temp_root("inventory-unresolved-shape");
        for unresolved in [
            json!([123, "bad", null]),
            json!([123]),
            json!(["bad"]),
            json!([null]),
            json!([[0, 0, null]]),
        ] {
            let patch = json!({ "inventory": { "items": {}, "unresolved": unresolved } });
            assert!(
                update_cuisine_record_in(&root, Some("CN:5"), &patch).is_err(),
                "{patch}"
            );
        }
        assert!(
            read_cuisine_record_in(&root, Some("CN:5")).unwrap()["record"]["inventory"].is_null()
        );
        // A file holding one is refused, not rewritten.
        std::fs::create_dir_all(root.join("config/cuisine")).unwrap();
        let raw = json!({
            "schema_version": 1, "cooking_level": null, "recipes": {}, "updated_at": null,
            "inventory": { "items": {}, "source": "scan", "updated_at": null, "unresolved": [123] },
        })
        .to_string();
        let path = root.join("config/cuisine/default.json");
        std::fs::write(&path, &raw).unwrap();
        assert!(read_cuisine_record_in(&root, Some("default")).is_err());
        assert!(
            update_cuisine_record_in(&root, Some("default"), &json!({ "cooking_level": 1 }))
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
    }

    #[test]
    fn the_first_write_lists_the_accounts_as_the_next_read_does() {
        let root = temp_root("first-write");
        let value =
            update_cuisine_record_in(&root, Some("CN:1"), &json!({ "cooking_level": 3 })).unwrap();
        assert_eq!(
            value["accounts"],
            json!([{ "key": "CN:1", "uid": "1", "is_active": false }])
        );
        assert_round_trip(&root, "CN:1", &value);
        // Without a request the next read opens that account, not an empty default record.
        assert_eq!(
            read_cuisine_record_in(&root, None).unwrap()["selected_key"],
            "CN:1"
        );
        // Once written, the default record is listed after the UIDs.
        let value =
            update_cuisine_record_in(&root, Some("default"), &json!({ "cooking_level": 2 }))
                .unwrap();
        let keys: Vec<&str> = value["accounts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, ["CN:1", "default"]);
        assert_round_trip(&root, "default", &value);
    }

    #[test]
    fn a_bad_recipe_entry_reads_as_unrecorded_but_a_bad_list_is_refused() {
        let root = temp_root("bad-entries");
        std::fs::create_dir_all(root.join("config/cuisine")).unwrap();
        let path = root.join("config/cuisine/default.json");
        let record = |recipes: Value, inventory: Value, collected: Value| {
            json!({
                "schema_version": 1, "cooking_level": null, "recipes": recipes,
                "inventory": inventory, "collected": collected, "updated_at": null,
            })
            .to_string()
        };
        // A broken recipe entry costs only that recipe, which reads as never recorded.
        let recipes = json!({
            "时鱼汤": { "state": "unlocked", "proficiency": 2 },
            "海鲜大铺面": { "state": "eaten" },
            "绵绵麦奶": { "state": "locked", "proficiency": 1 },
            "": { "state": "locked" },
        });
        std::fs::write(&path, record(recipes, Value::Null, Value::Null)).unwrap();
        let value = read_cuisine_record_in(&root, Some("default")).unwrap();
        let ids = |value: &Value| {
            value["record"]["recipes"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&value), ["时鱼汤"]);
        // The next write leaves it out of the file.
        update_cuisine_record_in(&root, Some("default"), &json!({ "cooking_level": 2 })).unwrap();
        let saved = read_json(&path).unwrap().unwrap();
        assert_eq!(
            saved["recipes"]
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>(),
            ["时鱼汤"]
        );
        // A broken inventory or collected list is refused whole: a material left out would
        // read as none owned or not collected.
        for raw in [
            record(
                json!({}),
                json!({ "items": { "41001": [-1] } }),
                Value::Null,
            ),
            record(
                json!({}),
                Value::Null,
                json!({ "items": ["fish"], "categories": [] }),
            ),
        ] {
            std::fs::write(&path, &raw).unwrap();
            assert!(
                read_cuisine_record_in(&root, Some("default")).is_err(),
                "{raw}"
            );
        }
    }

    #[test]
    fn temp_roots_are_removed_when_dropped() {
        let root = temp_root("guard");
        let path = root.to_path_buf();
        update_cuisine_record_in(&root, Some("CN:1"), &json!({ "cooking_level": 1 })).unwrap();
        assert!(path.join("config/cuisine/CN/1.json").is_file());
        drop(root);
        assert!(!path.exists());
    }
}
