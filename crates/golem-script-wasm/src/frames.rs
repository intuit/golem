//! Frames: capability records kept on the host and queried with Polars SQL.
//!
//! A program never holds the data. `table()` parks a capability's records here
//! and returns a handle; `fetch` runs one request and returns its rows:
//!
//! - `{"h": n}` is a frame this run already holds;
//! - `{"rows": [...]}` is records the program sent inline;
//! - `{"sql": q, "bind": {name: request}}` is a query over bound frames.
//!
//! Every result is held too, so a program can chain queries without moving
//! rows across the boundary.
//!
//! # What keeps a query bounded
//!
//! - **Only bound frames are tables.** Each query gets a fresh SQL context
//!   holding exactly the frames its request binds.
//! - **No files.** Polars is built without IO features, so `read_csv` and the
//!   rest are not table functions at all; a scan in a plan is refused anyway.
//! - **Joins are pre-flighted.** Before a query runs, every join's exact
//!   matched row count is computed from per-key counts, and a join that would
//!   match more than [`Limits::max_join_rows`] is refused.
//! - **Every node has a byte bound.** The optimized plan is walked with a
//!   static bound on each node's rows and bytes per row, and on the largest
//!   column any of its expressions evaluates. Anything whose size is not
//!   known to be bounded is refused. Measured: neither Polars nor DuckDB
//!   stops a single oversized allocation under a memory limit — one `lpad`
//!   reached 4 GB — so the bound has to hold before the query runs.

use std::cell::Cell;
use std::collections::BTreeMap;

use polars::prelude::*;
use polars::sql::SQLContext;
use polars_plan::dsl::DslPlan;
use polars_plan::plans::{AExpr, IRAggExpr, IRFunctionExpr, IRPlan, IRStringFunction, IR};
use polars_plan::prelude::Node;
use serde_json::{json, Value};

/// What frames one program may build and see.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Rows a fetch may return into the sandbox.
    pub max_fetch_rows: usize,
    /// Bytes of JSON a fetch may return into the sandbox.
    pub max_fetch_bytes: usize,
    /// Rows any one join may match.
    pub max_join_rows: u64,
    /// Bytes any one plan node may build, by its static bound.
    pub max_bytes: u64,
    /// Records one frame may hold.
    pub max_table_rows: usize,
    /// Bytes of SQL in one query.
    pub max_query_bytes: usize,
    /// Frames one program may hold.
    pub max_frames: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_fetch_rows: 10_000,
            max_fetch_bytes: 8 << 20,
            max_join_rows: 5_000_000,
            max_bytes: 512 << 20,
            max_table_rows: 1_000_000,
            max_query_bytes: 16 << 10,
            max_frames: 256,
        }
    }
}

/// The frames one program holds.
pub(crate) struct Frames {
    limits: Limits,
    held: Vec<DataFrame>,
}

impl Frames {
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            limits,
            held: Vec::new(),
        }
    }

    /// Keep the records a capability returned, as its payload's JSON text.
    pub(crate) fn table(&mut self, text: &[u8]) -> Result<String, String> {
        let df = crate::records::parse(text, self.limits.max_table_rows)?;
        let names = names(&df);
        let height = df.height();
        let h = self.hold(df)?;
        Ok(json!({"h": h, "height": height, "names": names}).to_string())
    }

    /// Run a request and return its rows.
    pub(crate) fn fetch(&mut self, request: &str) -> Result<String, String> {
        let req: Value = serde_json::from_str(request).map_err(|e| e.to_string())?;
        let df = match req.get("h").and_then(Value::as_u64) {
            Some(h) => self.held(h)?.clone(),
            None => {
                let lf = self.lazy(&req)?;
                let matched = preflight(&lf.logical_plan, &self.limits)?;
                admit(&lf, &self.limits, matched)?;
                lf.collect().map_err(|e| e.to_string())?
            }
        };
        if df.height() > self.limits.max_fetch_rows {
            return Err(format!(
                "result has {} rows; aggregate or LIMIT first (max {})",
                df.height(),
                self.limits.max_fetch_rows
            ));
        }
        let (names, cols) = columns_json(&df);
        let height = df.height();
        let h = self.hold(df)?;
        let out = json!({"h": h, "names": names, "height": height, "cols": cols}).to_string();
        if out.len() > self.limits.max_fetch_bytes {
            return Err(format!(
                "result is {} bytes; select fewer or narrower columns (max {})",
                out.len(),
                self.limits.max_fetch_bytes
            ));
        }
        Ok(out)
    }

    fn hold(&mut self, df: DataFrame) -> Result<usize, String> {
        if self.held.len() >= self.limits.max_frames {
            return Err(format!(
                "a program may hold at most {} frames",
                self.limits.max_frames
            ));
        }
        self.held.push(df);
        Ok(self.held.len() - 1)
    }

    fn held(&self, h: u64) -> Result<&DataFrame, String> {
        usize::try_from(h)
            .ok()
            .and_then(|h| self.held.get(h))
            .ok_or_else(|| "no such frame".to_string())
    }

    fn lazy(&self, req: &Value) -> Result<LazyFrame, String> {
        if let Some(h) = req.get("h").and_then(Value::as_u64) {
            return Ok(self.held(h)?.clone().lazy());
        }
        if let Some(rows) = req.get("rows") {
            return Ok(crate::records::of_rows(rows, self.limits.max_table_rows)?.lazy());
        }
        let query = req
            .get("sql")
            .and_then(Value::as_str)
            .ok_or("a frame request needs sql")?;
        if query.len() > self.limits.max_query_bytes {
            return Err(format!(
                "query is {} bytes (max {})",
                query.len(),
                self.limits.max_query_bytes
            ));
        }
        let mut ctx = SQLContext::new();
        if let Some(bind) = req.get("bind").and_then(Value::as_object) {
            for (name, inner) in bind {
                ctx.register(name, self.lazy(inner)?);
            }
        }
        ctx.execute(query).map_err(|e| e.to_string())
    }
}

fn names(df: &DataFrame) -> Vec<String> {
    df.get_column_names()
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn columns_json(df: &DataFrame) -> (Vec<String>, serde_json::Map<String, Value>) {
    let mut cols = serde_json::Map::new();
    for c in df.columns() {
        let values = c.as_materialized_series().iter().map(value_json).collect();
        cols.insert(c.name().to_string(), Value::Array(values));
    }
    (names(df), cols)
}

fn value_json(v: AnyValue) -> Value {
    match v {
        AnyValue::Null => Value::Null,
        AnyValue::Boolean(b) => json!(b),
        AnyValue::Int8(i) => json!(i),
        AnyValue::Int16(i) => json!(i),
        AnyValue::Int32(i) => json!(i),
        AnyValue::Int64(i) => json!(i),
        AnyValue::UInt8(i) => json!(i),
        AnyValue::UInt16(i) => json!(i),
        AnyValue::UInt32(i) => json!(i),
        AnyValue::UInt64(i) => json!(i),
        AnyValue::Float32(f) => {
            serde_json::Number::from_f64(f64::from(f)).map_or(Value::Null, Value::Number)
        }
        AnyValue::Float64(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
        AnyValue::String(s) => json!(s),
        AnyValue::StringOwned(s) => json!(s.as_str()),
        AnyValue::Date(days) => {
            let date = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)
                .and_then(|e| e.checked_add_signed(chrono::TimeDelta::days(i64::from(days))));
            date.map_or(Value::Null, |d| json!(d.to_string()))
        }
        AnyValue::List(s) => Value::Array(s.iter().map(value_json).collect()),
        other => json!(other.to_string()),
    }
}

/// Count every join's matched rows exactly before any of them runs.
///
/// Inner joins are counted first, so counting an outer join never runs an
/// inner one that has not been admitted. Returns the most any join matches.
pub(crate) fn preflight(plan: &DslPlan, limits: &Limits) -> Result<u64, String> {
    let joins: Vec<&DslPlan> = plan
        .into_iter()
        .filter(|p| matches!(p, DslPlan::Join { .. }))
        .collect();
    let mut worst = 0u64;
    for join in joins.into_iter().rev() {
        let DslPlan::Join {
            input_left,
            input_right,
            left_on,
            right_on,
            predicates,
            options,
        } = join
        else {
            continue;
        };
        let how = &options.args.how;
        if !predicates.is_empty() || left_on.is_empty() || matches!(how, JoinType::Cross) {
            return Err(format!("{how} joins are not allowed; join on equal keys"));
        }
        let side = |input: &DslPlan, on: &[Expr], n: &str| {
            let keys: Vec<Expr> = on
                .iter()
                .enumerate()
                .map(|(i, e)| e.clone().alias(format!("__k{i}")))
                .collect();
            LazyFrame::from(input.clone())
                .group_by(keys)
                .agg([len().alias(n)])
        };
        let keys: Vec<Expr> = (0..left_on.len()).map(|i| col(format!("__k{i}"))).collect();
        let mut args = JoinArgs::new(JoinType::Inner);
        args.nulls_equal = options.args.nulls_equal;
        let count = side(input_left, left_on, "__l")
            .join(side(input_right, right_on, "__r"), keys.clone(), keys, args)
            .select([
                (col("__l").cast(DataType::UInt64) * col("__r").cast(DataType::UInt64))
                    .sum()
                    .alias("m"),
            ]);
        admit(&count, limits, worst)?;
        let df = count.collect().map_err(|e| e.to_string())?;
        let matched = df
            .column("m")
            .ok()
            .and_then(|c| c.get(0).ok())
            .and_then(|v| v.extract::<u64>())
            .unwrap_or(0);
        if matched > limits.max_join_rows {
            return Err(format!(
                "a join would match {matched} rows (max {}); filter or aggregate first",
                limits.max_join_rows
            ));
        }
        worst = worst.max(matched);
    }
    Ok(worst)
}

/// Admit a query only if every node's static byte bound is within limits.
///
/// `matched` is the largest exact join count [`preflight`] found; filters only
/// ever move below a join, so no join in the optimized plan matches more.
pub(crate) fn admit(lf: &LazyFrame, limits: &Limits, matched: u64) -> Result<(), String> {
    let plan = lf.clone().to_alp_optimized().map_err(|e| e.to_string())?;
    Bound {
        plan: &plan,
        limits,
        matched,
        peak: Cell::new(0),
    }
    .node(plan.lp_top)
    .map(|_| ())
}

/// A bound on what one node produces.
struct Shape {
    rows: u64,
    /// Bytes per row, by column.
    widths: BTreeMap<String, u64>,
    /// Bytes held regardless of rows, when known better than rows × widths.
    held: Option<u64>,
}

impl Shape {
    fn widest(&self) -> u64 {
        self.widths.values().copied().max().unwrap_or(16)
    }

    fn width(&self, name: &str) -> u64 {
        self.widths
            .get(name)
            .copied()
            .unwrap_or_else(|| self.widest())
    }

    fn bytes(&self) -> u64 {
        if let Some(held) = self.held {
            return held;
        }
        let row = self.widths.values().fold(0u64, |a, w| a.saturating_add(*w));
        row.saturating_mul(self.rows)
    }
}

struct Bound<'a> {
    plan: &'a IRPlan,
    limits: &'a Limits,
    matched: u64,
    /// The largest column any expression of the current node evaluates.
    peak: Cell<u64>,
}

/// Per-expression context: rows feeding an aggregation, and how far an
/// `explode` can multiply rows.
struct Rows {
    input: u64,
    explode: u64,
}

impl Rows {
    fn of(s: &Shape) -> Self {
        Self {
            input: s.rows,
            explode: 1,
        }
    }
}

impl Bound<'_> {
    fn node(&self, node: Node) -> Result<Shape, String> {
        let outer = self.peak.replace(0);
        let shape = self.shape(node);
        let peak = self.peak.replace(outer);
        let shape = shape?;
        let bytes = shape.bytes().saturating_add(peak);
        if bytes > self.limits.max_bytes {
            return Err(format!(
                "query could build {} MiB (max {} MiB); aggregate earlier, filter first, or select fewer or narrower columns",
                bytes >> 20,
                self.limits.max_bytes >> 20
            ));
        }
        Ok(shape)
    }

    fn shape(&self, node: Node) -> Result<Shape, String> {
        match self.plan.lp_arena.get(node) {
            IR::DataFrameScan {
                df, output_schema, ..
            } => {
                let height = df.height() as u64;
                let mut widths = BTreeMap::new();
                for c in df.columns() {
                    let name = c.name().as_str();
                    if output_schema
                        .as_ref()
                        .is_some_and(|s| s.get(name).is_none())
                    {
                        continue;
                    }
                    let size = c.as_materialized_series().estimated_size() as u64;
                    widths.insert(name.to_string(), size / height.max(1) + 1);
                }
                Ok(Shape {
                    rows: height,
                    widths,
                    held: None,
                })
            }
            IR::Slice { input, len, .. } => {
                let mut s = self.node(*input)?;
                s.rows = s.rows.min(u64::from(*len));
                s.held = None;
                Ok(s)
            }
            IR::Filter { input, predicate } => {
                let s = self.node(*input)?;
                self.expr(predicate.node(), &s, &mut Rows::of(&s))?;
                Ok(s)
            }
            IR::SimpleProjection { input, columns } => {
                let s = self.node(*input)?;
                let widths = columns
                    .iter_names()
                    .map(|n| (n.to_string(), s.width(n)))
                    .collect();
                Ok(Shape {
                    rows: s.rows,
                    widths,
                    held: None,
                })
            }
            IR::Select { input, expr, .. } => {
                let s = self.node(*input)?;
                let mut rows = Rows::of(&s);
                let mut widths = BTreeMap::new();
                for e in expr {
                    let w = self.expr(e.node(), &s, &mut rows)?;
                    widths.insert(name_of(e), w);
                }
                // A select of literals is one row even over no rows, and a
                // select of aggregates is one row over any number.
                let arena = &self.plan.expr_arena;
                let rows = if expr.iter().all(|e| e.is_scalar(arena)) {
                    1
                } else {
                    s.rows.max(1).saturating_mul(rows.explode)
                };
                Ok(Shape {
                    rows,
                    widths,
                    held: None,
                })
            }
            IR::HStack { input, exprs, .. } => {
                let mut s = self.node(*input)?;
                s.held = None;
                let mut rows = Rows::of(&s);
                let mut added = Vec::new();
                for e in exprs {
                    added.push((name_of(e), self.expr(e.node(), &s, &mut rows)?));
                }
                s.widths.extend(added);
                s.rows = s.rows.max(1).saturating_mul(rows.explode);
                Ok(s)
            }
            IR::Sort {
                input,
                by_column,
                slice,
                ..
            } => {
                let mut s = self.node(*input)?;
                for e in by_column {
                    self.expr(e.node(), &s, &mut Rows::of(&s))?;
                }
                if let Some((_, len, _)) = slice {
                    s.rows = s.rows.min(*len as u64);
                }
                Ok(s)
            }
            IR::Cache { input, .. } | IR::Distinct { input, .. } => self.node(*input),
            IR::GroupBy {
                input,
                keys,
                aggs,
                apply,
                ..
            } => {
                if apply.is_some() {
                    return Err("group-by callbacks are not allowed".into());
                }
                let s = self.node(*input)?;
                let mut rows = Rows::of(&s);
                let mut widths = BTreeMap::new();
                for e in keys.iter().chain(aggs) {
                    let w = self.expr(e.node(), &s, &mut rows)?;
                    widths.insert(name_of(e), w);
                }
                Ok(Shape {
                    rows: s.rows.max(1),
                    widths,
                    held: None,
                })
            }
            IR::Join {
                input_left,
                input_right,
                schema,
                left_on,
                right_on,
                options,
            } => {
                let how = &options.args.how;
                let equi = matches!(
                    how,
                    JoinType::Inner
                        | JoinType::Left
                        | JoinType::Right
                        | JoinType::Full
                        | JoinType::Semi
                        | JoinType::Anti
                );
                if !equi || options.options.is_some() {
                    return Err(format!("{how} joins are not allowed; join on equal keys"));
                }
                let l = self.node(*input_left)?;
                let r = self.node(*input_right)?;
                for e in left_on {
                    self.expr(e.node(), &l, &mut Rows::of(&l))?;
                }
                for e in right_on {
                    self.expr(e.node(), &r, &mut Rows::of(&r))?;
                }
                let matched = l.rows.saturating_mul(r.rows).min(self.matched);
                let rows = match how {
                    JoinType::Semi | JoinType::Anti => l.rows,
                    JoinType::Inner => matched,
                    JoinType::Left => matched.saturating_add(l.rows),
                    JoinType::Right => matched.saturating_add(r.rows),
                    _ => matched.saturating_add(l.rows).saturating_add(r.rows),
                };
                let widest = l.widest().max(r.widest());
                let widths = schema
                    .iter_names()
                    .map(|n| {
                        let w = l.widths.get(n.as_str()).or(r.widths.get(n.as_str()));
                        (n.to_string(), w.copied().unwrap_or(widest))
                    })
                    .collect();
                Ok(Shape {
                    rows,
                    widths,
                    held: None,
                })
            }
            IR::Union { inputs, .. } => {
                let mut out = Shape {
                    rows: 0,
                    widths: BTreeMap::new(),
                    held: None,
                };
                for i in inputs {
                    let s = self.node(*i)?;
                    out.rows = out.rows.saturating_add(s.rows);
                    for (n, w) in s.widths {
                        let e = out.widths.entry(n).or_insert(0);
                        *e = (*e).max(w);
                    }
                }
                Ok(out)
            }
            IR::HConcat { inputs, .. } => {
                let mut out = Shape {
                    rows: 0,
                    widths: BTreeMap::new(),
                    held: None,
                };
                let mut held = 0u64;
                for i in inputs {
                    let s = self.node(*i)?;
                    held = held.saturating_add(s.bytes());
                    out.rows = out.rows.max(s.rows);
                    out.widths.extend(s.widths);
                }
                out.held = Some(held);
                Ok(out)
            }
            IR::Scan { .. } => Err("reading files from SQL is not allowed".into()),
            other => Err(format!("{} is not allowed in a query", other.name())),
        }
    }

    /// A bound on the bytes per row `node` produces, refusing anything that
    /// is not known to be bounded.
    ///
    /// Every expression materializes a column, even one an aggregate then
    /// reduces to a number, so each counts against the node.
    fn expr(&self, node: Node, s: &Shape, rows: &mut Rows) -> Result<u64, String> {
        let w = self.width(node, s, rows)?;
        // An aggregate's width already covers every row it reduced.
        let whole = match self.plan.expr_arena.get(node) {
            AExpr::Agg(_) => true,
            AExpr::Function { function, .. } => matches!(
                function,
                IRFunctionExpr::StringExpr(IRStringFunction::ConcatVertical { .. })
            ),
            _ => false,
        };
        let column = if whole {
            w
        } else {
            w.saturating_mul(rows.input.max(1))
        };
        self.peak.set(self.peak.get().max(column));
        Ok(w)
    }

    fn width(&self, node: Node, s: &Shape, rows: &mut Rows) -> Result<u64, String> {
        let arena = &self.plan.expr_arena;
        Ok(match arena.get(node) {
            AExpr::Column(name) => s.width(name),
            AExpr::Literal(lit) => lit.extract_str().map_or(16, |t| t.len() as u64 + 1),
            AExpr::Len => 8,
            AExpr::BinaryExpr { left, op, right } => {
                let sum = self
                    .expr(*left, s, rows)?
                    .saturating_add(self.expr(*right, s, rows)?);
                // `+` concatenates strings; every other operator yields a
                // number or a boolean.
                if matches!(op, Operator::Plus) {
                    sum
                } else {
                    16
                }
            }
            AExpr::Cast { expr, .. } => self.expr(*expr, s, rows)?.saturating_add(32),
            AExpr::Sort { expr, .. } => self.expr(*expr, s, rows)?,
            AExpr::Gather { expr, idx, .. } => {
                self.expr(*idx, s, rows)?;
                self.expr(*expr, s, rows)?
            }
            AExpr::SortBy { expr, by, .. } => {
                for b in by {
                    self.expr(*b, s, rows)?;
                }
                self.expr(*expr, s, rows)?
            }
            AExpr::Filter { input, by } => {
                self.expr(*by, s, rows)?;
                self.expr(*input, s, rows)?
            }
            AExpr::Ternary {
                predicate,
                truthy,
                falsy,
            } => {
                self.expr(*predicate, s, rows)?;
                self.expr(*truthy, s, rows)?
                    .max(self.expr(*falsy, s, rows)?)
            }
            AExpr::Explode { expr, .. } => {
                let w = self.expr(*expr, s, rows)?;
                rows.explode = rows.explode.max(w);
                w
            }
            AExpr::Over {
                function,
                partition_by,
                order_by,
                ..
            } => {
                for p in partition_by {
                    self.expr(*p, s, rows)?;
                }
                if let Some((o, _)) = order_by {
                    self.expr(*o, s, rows)?;
                }
                self.expr(*function, s, rows)?
            }
            AExpr::Agg(agg) => self.agg(agg, s, rows)?,
            AExpr::Function {
                input, function, ..
            } => {
                let args: Vec<Node> = input.iter().map(|e| e.node()).collect();
                self.function(function, &args, s, rows)?
            }
            other => return Err(format!("expression {other:?} is not allowed in a query")),
        })
    }

    fn agg(&self, agg: &IRAggExpr, s: &Shape, rows: &mut Rows) -> Result<u64, String> {
        Ok(match agg {
            IRAggExpr::Implode { input, .. } => self
                .expr(*input, s, rows)?
                .saturating_add(16)
                .saturating_mul(rows.input),
            IRAggExpr::AggGroups(input) => {
                self.expr(*input, s, rows)?;
                rows.input.saturating_mul(8)
            }
            IRAggExpr::Count { input, .. } | IRAggExpr::NUnique(input) => {
                self.expr(*input, s, rows)?;
                8
            }
            IRAggExpr::Median(input)
            | IRAggExpr::Mean(input)
            | IRAggExpr::Sum(input)
            | IRAggExpr::Std(input, _)
            | IRAggExpr::Var(input, _) => {
                self.expr(*input, s, rows)?;
                16
            }
            IRAggExpr::Min { input, .. }
            | IRAggExpr::Max { input, .. }
            | IRAggExpr::Item { input, .. }
            | IRAggExpr::First(input)
            | IRAggExpr::FirstNonNull(input)
            | IRAggExpr::Last(input)
            | IRAggExpr::LastNonNull(input) => self.expr(*input, s, rows)?,
            #[allow(unreachable_patterns)]
            other => return Err(format!("aggregation {other:?} is not allowed in a query")),
        })
    }

    fn function(
        &self,
        function: &IRFunctionExpr,
        args: &[Node],
        s: &Shape,
        rows: &mut Rows,
    ) -> Result<u64, String> {
        let mut widths = Vec::with_capacity(args.len());
        for a in args {
            widths.push(self.expr(*a, s, rows)?);
        }
        let total = widths.iter().fold(16u64, |a, w| a.saturating_add(*w));
        let first = widths.first().copied().unwrap_or(16);
        let text = |i: usize| -> Option<&str> {
            match self.plan.expr_arena.get(*args.get(i)?) {
                AExpr::Literal(lit) => lit.extract_str(),
                _ => None,
            }
        };
        let number = |i: usize| -> Option<u64> {
            match self.plan.expr_arena.get(*args.get(i)?) {
                AExpr::Literal(lit) => lit.extract_i64().ok().and_then(|n| u64::try_from(n).ok()),
                _ => None,
            }
        };
        Ok(match function {
            IRFunctionExpr::StringExpr(f) => match f {
                IRStringFunction::PadStart { .. }
                | IRStringFunction::PadEnd { .. }
                | IRStringFunction::ZFill => {
                    let n = number(1).ok_or("pad and zfill need a literal length")?;
                    // Bytes, not characters: a fill character is up to 4.
                    first.max(n.saturating_mul(4))
                }
                IRStringFunction::Replace { literal, .. } => {
                    let with = text(2).ok_or("replace needs a literal replacement")?;
                    let pattern = text(1).ok_or("replace needs a literal pattern")?;
                    if *literal && !pattern.is_empty() && with.len() <= pattern.len() {
                        first
                    } else {
                        // Every position can match, and in a regex each `$`
                        // group can expand to the whole input.
                        let groups = with.matches('$').count() as u64;
                        let each = (with.len() as u64).saturating_add(groups.saturating_mul(first));
                        first.saturating_add(first.saturating_add(1).saturating_mul(each))
                    }
                }
                IRStringFunction::ConcatVertical { delimiter, .. } => first
                    .saturating_add(delimiter.len() as u64)
                    .saturating_mul(rows.input),
                IRStringFunction::ConcatHorizontal { delimiter, .. } => {
                    total.saturating_add((delimiter.len() as u64).saturating_mul(args.len() as u64))
                }
                IRStringFunction::Format { format, .. } => {
                    total.saturating_add(format.len() as u64)
                }
                IRStringFunction::Uppercase | IRStringFunction::Lowercase => {
                    first.saturating_mul(3)
                }
                IRStringFunction::Contains { .. }
                | IRStringFunction::StartsWith
                | IRStringFunction::EndsWith
                | IRStringFunction::LenBytes
                | IRStringFunction::LenChars
                | IRStringFunction::CountMatches(_)
                | IRStringFunction::Find { .. }
                | IRStringFunction::Strptime(..) => 16,
                // Lists of pieces: at most every byte, plus a 16-byte view each.
                IRStringFunction::Split(_)
                | IRStringFunction::SplitN(_)
                | IRStringFunction::SplitExact { .. }
                | IRStringFunction::SplitRegex { .. }
                | IRStringFunction::ExtractAll => first.saturating_mul(17),
                _ => total.saturating_mul(2),
            },
            // Numbers, booleans and dates out, whatever came in.
            IRFunctionExpr::Boolean(_)
            | IRFunctionExpr::TemporalExpr(_)
            | IRFunctionExpr::Abs
            | IRFunctionExpr::Negate
            | IRFunctionExpr::Pow(_)
            | IRFunctionExpr::Trigonometry(_)
            | IRFunctionExpr::Atan2
            | IRFunctionExpr::Sign
            | IRFunctionExpr::Round { .. }
            | IRFunctionExpr::RoundSF { .. }
            | IRFunctionExpr::Truncate { .. }
            | IRFunctionExpr::Floor
            | IRFunctionExpr::Ceil
            | IRFunctionExpr::Log
            | IRFunctionExpr::Log1p
            | IRFunctionExpr::Exp
            | IRFunctionExpr::Clip { .. }
            | IRFunctionExpr::CumCount { .. }
            | IRFunctionExpr::CumSum { .. }
            | IRFunctionExpr::CumProd { .. }
            | IRFunctionExpr::CumMin { .. }
            | IRFunctionExpr::CumMax { .. }
            | IRFunctionExpr::Rank { .. }
            | IRFunctionExpr::NullCount
            | IRFunctionExpr::ArgMin
            | IRFunctionExpr::ArgMax
            | IRFunctionExpr::Product
            | IRFunctionExpr::Quantile { .. } => 16,
            IRFunctionExpr::Range(_)
            | IRFunctionExpr::Repeat
            | IRFunctionExpr::Reshape(_)
            | IRFunctionExpr::ConcatExpr { .. } => {
                return Err(format!("{function} is not allowed in a query"))
            }
            _ => total,
        })
    }
}

fn name_of(e: &polars_plan::plans::expr_ir::ExprIR) -> String {
    e.output_name_inner()
        .get()
        .map_or_else(String::new, |n| n.to_string())
}
