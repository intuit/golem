//! Records to columns in one pass over JSON text.
//!
//! A capability's payload is parsed straight into typed column builders and
//! never into a value tree: at 100k records the tree costs more than the query.
//!
//! The records are a list of objects: the payload itself, its `items`, or its
//! only list field. A column is boolean, integer, float, ISO date or string
//! when every non-null value is; a column that mixes kinds keeps each value's
//! JSON text.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;

use polars::prelude::*;
use serde::de::value::{MapAccessDeserializer, SeqAccessDeserializer};
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

const NOT_RECORDS: &str = "table() needs a capability that returns a list of records (objects)";

/// Parse a capability payload's records.
pub(crate) fn parse(text: &[u8], max_rows: usize) -> Result<DataFrame, String> {
    let over = Cell::new(false);
    let mut de = serde_json::Deserializer::from_slice(text);
    let found = Top {
        max_rows,
        over: &over,
    }
    .deserialize(&mut de);
    if over.get() {
        return Err(format!("more records than a frame holds ({max_rows})"));
    }
    let found = found.map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    found.filter(|t| t.records).ok_or(NOT_RECORDS)?.finish()
}

/// Build a frame from records a program sent inline.
pub(crate) fn of_rows(rows: &serde_json::Value, max_rows: usize) -> Result<DataFrame, String> {
    let over = Cell::new(false);
    let mut table = Table::new(max_rows, &over);
    let parsed = List(&mut table).deserialize(rows);
    if over.get() {
        return Err(format!("more rows than a frame holds ({max_rows})"));
    }
    parsed.map_err(|e| e.to_string())?;
    if !table.records {
        return Err("every row must be an object".into());
    }
    table.finish()
}

struct Table<'a, 'de> {
    max_rows: usize,
    over: &'a Cell<bool>,
    index: HashMap<String, usize>,
    cols: Vec<(String, Col<'de>)>,
    rows: usize,
    records: bool,
}

impl<'a, 'de> Table<'a, 'de> {
    fn new(max_rows: usize, over: &'a Cell<bool>) -> Self {
        Self {
            max_rows,
            over,
            index: HashMap::new(),
            cols: Vec::new(),
            rows: 0,
            records: true,
        }
    }

    /// Set field `key`, the `nth` in its record, on the current row.
    fn put(&mut self, nth: usize, key: Cow<'de, str>, value: Scalar<'de>) {
        // Records nearly always share one key order; skip the hash when so.
        let at = match self.cols.get(nth).filter(|(name, _)| *name == key) {
            Some(_) => nth,
            None => match self.index.get(key.as_ref()) {
                Some(&at) => at,
                None => {
                    let at = self.cols.len();
                    self.index.insert(key.to_string(), at);
                    self.cols.push((key.into_owned(), Col::Null));
                    at
                }
            },
        };
        self.cols[at].1.put(self.rows, value);
    }

    fn finish(self) -> Result<DataFrame, String> {
        let rows = self.rows;
        let columns = self
            .cols
            .into_iter()
            .map(|(name, col)| col.finish(&name, rows))
            .collect::<Vec<_>>();
        DataFrame::new(rows, columns).map_err(|e| e.to_string())
    }
}

/// One field value.
enum Scalar<'de> {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Cow<'de, str>),
    /// A nested list or object, as JSON text.
    Json(String),
}

impl Scalar<'_> {
    fn text(&self) -> Option<String> {
        match self {
            Self::Null => None,
            Self::Bool(b) => Some(b.to_string()),
            Self::Int(i) => Some(i.to_string()),
            Self::Float(f) => Some(float_text(*f)),
            Self::Str(s) => Some(s.to_string()),
            Self::Json(j) => Some(j.clone()),
        }
    }
}

fn float_text(f: f64) -> String {
    serde_json::Number::from_f64(f).map_or_else(|| "null".into(), |n| n.to_string())
}

/// A column being built; each typed vector holds one entry per row so far.
enum Col<'de> {
    Null,
    Bool(Vec<Option<bool>>),
    Int(Vec<Option<i64>>),
    Float(Vec<Option<f64>>),
    Str(Vec<Option<Cow<'de, str>>>),
}

fn fit<T>(v: &mut Vec<Option<T>>, row: usize) {
    v.truncate(row);
    v.resize_with(row, || None);
}

impl<'de> Col<'de> {
    #[allow(clippy::cast_precision_loss)]
    fn put(&mut self, row: usize, value: Scalar<'de>) {
        match (&mut *self, value) {
            (_, Scalar::Null) => {}
            (Self::Null, Scalar::Bool(b)) => {
                *self = Self::Bool(vec![None; row]).with(row, Scalar::Bool(b));
            }
            (Self::Null, Scalar::Int(i)) => {
                *self = Self::Int(vec![None; row]).with(row, Scalar::Int(i));
            }
            (Self::Null, Scalar::Float(f)) => {
                *self = Self::Float(vec![None; row]).with(row, Scalar::Float(f));
            }
            (Self::Null, v) => *self = Self::Str(Vec::new()).with(row, v),
            (Self::Bool(c), Scalar::Bool(b)) => {
                fit(c, row);
                c.push(Some(b));
            }
            (Self::Int(c), Scalar::Int(i)) => {
                fit(c, row);
                c.push(Some(i));
            }
            (Self::Int(c), Scalar::Float(f)) => {
                let floats = c.iter().map(|i| i.map(|i| i as f64)).collect();
                *self = Self::Float(floats).with(row, Scalar::Float(f));
            }
            (Self::Float(c), Scalar::Float(f)) => {
                fit(c, row);
                c.push(Some(f));
            }
            (Self::Float(c), Scalar::Int(i)) => {
                fit(c, row);
                c.push(Some(i as f64));
            }
            (Self::Str(c), Scalar::Str(s)) => {
                fit(c, row);
                c.push(Some(s));
            }
            (Self::Str(c), v) => {
                fit(c, row);
                c.push(v.text().map(Cow::Owned));
            }
            (_, v) => {
                let text = self.texts();
                *self = Self::Str(text).with(row, Scalar::Json(v.text().unwrap_or_default()));
            }
        }
    }

    fn with(mut self, row: usize, value: Scalar<'de>) -> Self {
        self.put(row, value);
        self
    }

    /// Every entry so far as JSON text, for a column that turned out mixed.
    fn texts(&self) -> Vec<Option<Cow<'de, str>>> {
        let text = |s: Option<String>| s.map(Cow::Owned);
        match self {
            Self::Null => Vec::new(),
            Self::Bool(c) => c.iter().map(|v| text(v.map(|b| b.to_string()))).collect(),
            Self::Int(c) => c.iter().map(|v| text(v.map(|i| i.to_string()))).collect(),
            Self::Float(c) => c.iter().map(|v| text(v.map(float_text))).collect(),
            Self::Str(c) => c.clone(),
        }
    }

    fn finish(self, name: &str, rows: usize) -> Column {
        let name = PlSmallStr::from(name);
        match self {
            Self::Null => Column::full_null(name, rows, &DataType::Null),
            Self::Bool(mut c) => {
                fit(&mut c, rows);
                Column::new(name, c)
            }
            Self::Int(mut c) => {
                fit(&mut c, rows);
                Column::new(name, c)
            }
            Self::Float(mut c) => {
                fit(&mut c, rows);
                Column::new(name, c)
            }
            Self::Str(mut c) => {
                fit(&mut c, rows);
                let strs: Vec<Option<&str>> = c.iter().map(|s| s.as_deref()).collect();
                dates(&name, &strs).unwrap_or_else(|| Column::new(name, strs))
            }
        }
    }
}

/// JSON has no date type; a column of ISO dates is one.
fn dates(name: &PlSmallStr, strs: &[Option<&str>]) -> Option<Column> {
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)?;
    let days = strs
        .iter()
        .map(|s| s.map_or(Some(None), |s| iso_days(s, epoch).map(Some)))
        .collect::<Option<Vec<_>>>()?;
    Column::new(name.clone(), days).cast(&DataType::Date).ok()
}

/// Days since `epoch` of an exact `YYYY-MM-DD`.
fn iso_days(s: &str, epoch: chrono::NaiveDate) -> Option<i32> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| {
        b[r].iter().try_fold(0u32, |n, &c| {
            c.is_ascii_digit().then(|| n * 10 + u32::from(c - b'0'))
        })
    };
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let date = chrono::NaiveDate::from_ymd_opt(i32::try_from(y).ok()?, m, d)?;
    i32::try_from((date - epoch).num_days()).ok()
}

/// The payload: a list of records, or an object holding one.
#[derive(Clone, Copy)]
struct Top<'a> {
    max_rows: usize,
    over: &'a Cell<bool>,
}

impl<'a, 'de> DeserializeSeed<'de> for Top<'a> {
    type Value = Option<Table<'a, 'de>>;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        de.deserialize_any(self)
    }
}

impl<'a, 'de> Visitor<'de> for Top<'a> {
    type Value = Option<Table<'a, 'de>>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a list of records")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        let mut table = Table::new(self.max_rows, self.over);
        List(&mut table).visit_seq(seq)?;
        Ok(Some(table))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let (mut items, mut lists, mut only) = (None, 0, None);
        while let Some(Key(key)) = map.next_key()? {
            let found = map.next_value_seed(Field(self))?;
            match (key.as_ref(), found) {
                ("items", Some(t)) => items = Some(t),
                (_, Some(t)) => {
                    lists += 1;
                    only = Some(t);
                }
                (_, None) => {}
            }
        }
        Ok(items.or(only.filter(|_| lists == 1)))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// A field of the payload object: a list is parsed as records, the rest skipped.
struct Field<'a>(Top<'a>);

impl<'a, 'de> DeserializeSeed<'de> for Field<'a> {
    type Value = Option<Table<'a, 'de>>;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        de.deserialize_any(self)
    }
}

impl<'a, 'de> Visitor<'de> for Field<'a> {
    type Value = Option<Table<'a, 'de>>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any value")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        self.0.visit_seq(seq)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        IgnoredAny.visit_map(map).map(|_| None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// A list of records, appended to a table.
struct List<'t, 'a, 'de>(&'t mut Table<'a, 'de>);

impl<'de> DeserializeSeed<'de> for List<'_, '_, 'de> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<(), D::Error> {
        de.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for List<'_, '_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a list of records")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while self.0.records {
            match seq.next_element_seed(Row(&mut *self.0))? {
                Some(true) => self.0.rows += 1,
                Some(false) => self.0.records = false,
                None => return Ok(()),
            }
            if self.0.rows > self.0.max_rows {
                self.0.over.set(true);
                return Err(serde::de::Error::custom("too many records"));
            }
        }
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(())
    }
}

/// One record; `false` when the element is not an object.
struct Row<'t, 'a, 'de>(&'t mut Table<'a, 'de>);

impl<'de> DeserializeSeed<'de> for Row<'_, '_, 'de> {
    type Value = bool;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<bool, D::Error> {
        de.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Row<'_, '_, 'de> {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a record")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        let mut nth = 0;
        while let Some(Key(key)) = map.next_key()? {
            let value = map.next_value()?;
            self.0.put(nth, key, value);
            nth += 1;
        }
        Ok(true)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<bool, A::Error> {
        IgnoredAny.visit_seq(seq).map(|_| false)
    }

    fn visit_unit<E>(self) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_bool<E>(self, _: bool) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_i64<E>(self, _: i64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_u64<E>(self, _: u64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_f64<E>(self, _: f64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_str<E>(self, _: &str) -> Result<bool, E> {
        Ok(false)
    }
}

/// An object key, borrowed from the text when it has no escapes.
struct Key<'de>(Cow<'de, str>);

impl<'de> serde::Deserialize<'de> for Key<'de> {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Key<'de>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a key")
            }

            fn visit_borrowed_str<E>(self, s: &'de str) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Borrowed(s)))
            }

            fn visit_str<E>(self, s: &str) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Owned(s.to_string())))
            }

            fn visit_string<E>(self, s: String) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Owned(s)))
            }
        }
        de.deserialize_str(V)
    }
}

impl<'de> serde::Deserialize<'de> for Scalar<'de> {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Scalar<'de>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("any value")
            }

            fn visit_unit<E>(self) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Null)
            }

            fn visit_bool<E>(self, b: bool) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Bool(b))
            }

            fn visit_i64<E>(self, i: i64) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Int(i))
            }

            #[allow(clippy::cast_precision_loss)]
            fn visit_u64<E>(self, u: u64) -> Result<Scalar<'de>, E> {
                Ok(i64::try_from(u).map_or(Scalar::Float(u as f64), Scalar::Int))
            }

            fn visit_f64<E>(self, f: f64) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Float(f))
            }

            fn visit_borrowed_str<E>(self, s: &'de str) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Str(Cow::Borrowed(s)))
            }

            fn visit_str<E>(self, s: &str) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Str(Cow::Owned(s.to_string())))
            }

            fn visit_string<E>(self, s: String) -> Result<Scalar<'de>, E> {
                Ok(Scalar::Str(Cow::Owned(s)))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Scalar<'de>, A::Error> {
                let v: serde_json::Value =
                    serde::Deserialize::deserialize(SeqAccessDeserializer::new(seq))?;
                Ok(Scalar::Json(v.to_string()))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Scalar<'de>, A::Error> {
                let v: serde_json::Value =
                    serde::Deserialize::deserialize(MapAccessDeserializer::new(map))?;
                Ok(Scalar::Json(v.to_string()))
            }
        }
        de.deserialize_any(V)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
