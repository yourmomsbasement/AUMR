//! `victory memreport <trace.json>`: inspect a Phase 1 memory-ledger trace
//! (category breakdown, top allocations, alias groups, and timeline).

use std::path::Path;

use anyhow::{Context, Result};
use victory_memory::MemoryTrace;

fn fmt_mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64)
}

fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

pub(crate) fn run(trace_path: &Path, top: usize, timeline: bool, aliases: bool) -> Result<()> {
    let raw = std::fs::read_to_string(trace_path)
        .with_context(|| format!("reading memory trace {}", trace_path.display()))?;
    let trace = MemoryTrace::from_json(&raw)
        .map_err(|e| anyhow::anyhow!("parsing {}: {e}", trace_path.display()))?;

    println!("Memory report: {}", trace_path.display());
    println!(
        "Snapshots: {}  Top allocations recorded: {}  Alias groups (>=2 views): {}",
        trace.snapshots.len(),
        trace.top_allocations.len(),
        trace.alias_groups.len()
    );

    if let Some(latest) = trace.snapshots.last() {
        let peak_priv = trace
            .snapshots
            .iter()
            .map(|s| s.process_private_bytes)
            .max()
            .unwrap_or(0);
        let peak_ws = trace
            .snapshots
            .iter()
            .map(|s| s.process_peak_working_set_bytes.max(s.process_working_set_bytes))
            .max()
            .unwrap_or(0);

        println!();
        println!(
            "Latest (t={} ms, frame {}): private={} (peak {}), working_set={} (peak {}), vram={}/{}",
            latest.elapsed_ms,
            latest.frame,
            fmt_gib(latest.process_private_bytes),
            fmt_gib(peak_priv),
            fmt_gib(latest.process_working_set_bytes),
            fmt_gib(peak_ws),
            fmt_gib(latest.vram_used_bytes),
            fmt_gib(latest.vram_budget_bytes),
        );
        println!(
            "Accounted private bytes: {:.1}%  (unattributed: {})",
            latest.accounted_pct,
            fmt_gib(latest.unattributed_private_bytes)
        );

        println!();
        println!(
            "{:<18} {:>6} {:>12} {:>12} {:>12}",
            "Category", "Count", "Reserved", "Committed", "Resident"
        );
        println!("{}", "-".repeat(64));
        let mut cats: Vec<_> = latest.categories.iter().collect();
        cats.sort_by(|a, b| b.1.committed.cmp(&a.1.committed));
        for (cat, cs) in cats {
            println!(
                "{:<18} {:>6} {:>12} {:>12} {:>12}",
                cat.as_str(),
                cs.count,
                fmt_mib(cs.reserved),
                fmt_mib(cs.committed),
                fmt_mib(cs.resident),
            );
        }
    }

    if !trace.top_allocations.is_empty() {
        println!();
        println!("Top {} allocations by peak committed:", top.min(trace.top_allocations.len()));
        println!(
            "{:<18} {:<15} {:>11} {:>11} {:>11} {:>9}  Caller",
            "Base", "Category", "Reserved", "PeakComm", "Resident", "Life(ms)"
        );
        println!("{}", "-".repeat(96));
        for a in trace.top_allocations.iter().take(top) {
            let life = match a.freed_ms {
                Some(f) => format!("{}", f.saturating_sub(a.created_ms)),
                None => "live".to_owned(),
            };
            println!(
                "{:#018x} {:<15} {:>11} {:>11} {:>11} {:>9}  {}",
                a.base,
                a.category.as_str(),
                fmt_mib(a.reserved),
                fmt_mib(a.peak_committed),
                fmt_mib(a.resident),
                life,
                a.caller,
            );
        }
    }

    if aliases && !trace.alias_groups.is_empty() {
        println!();
        println!("Alias groups ({}):", trace.alias_groups.len());
        for (group, bases) in &trace.alias_groups {
            let preview: Vec<String> = bases.iter().take(8).map(|b| format!("{b:#x}")).collect();
            let extra = bases.len().saturating_sub(preview.len());
            if extra > 0 {
                println!(
                    "  section {group:#x}: {} views [{}, ... (+{extra} more)]",
                    bases.len(),
                    preview.join(", ")
                );
            } else {
                println!("  section {group:#x}: {} views [{}]", bases.len(), preview.join(", "));
            }
        }
    }

    if timeline && !trace.snapshots.is_empty() {
        println!();
        println!(
            "{:>9} {:>8} {:>10} {:>10} {:>8} {:>10}",
            "Time(ms)", "Frame", "Private", "WorkSet", "Acct(%)", "VRAM"
        );
        println!("{}", "-".repeat(61));
        for s in &trace.snapshots {
            println!(
                "{:>9} {:>8} {:>10} {:>10} {:>7.1}% {:>10}",
                s.elapsed_ms,
                s.frame,
                fmt_gib(s.process_private_bytes),
                fmt_gib(s.process_working_set_bytes),
                s.accounted_pct,
                fmt_gib(s.vram_used_bytes),
            );
        }
    }

    Ok(())
}
