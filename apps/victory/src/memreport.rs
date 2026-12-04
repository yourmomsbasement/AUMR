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

pub(crate) fn run(
    trace_path: &Path,
    top: usize,
    timeline: bool,
    aliases: bool,
    candidates: bool,
    replacements: bool,
) -> Result<()> {
    if replacements {
        println!(
            "Phase 7 replacement mode (VICTORY_REPLACE): {}",
            victory_memory::replace::ReplaceMode::from_env().as_str()
        );
        println!(
            "Registered title replacements: 0 (no real-title entries enabled yet; Phase 7h/7i gated)"
        );
    }

    if candidates {
        return run_candidates(trace_path, top);
    }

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

    if trace.version >= 2 {
        println!("Restore: {:?}", trace.restore);
        println!("Page state: {:?}", trace.page_state);
        for row in &trace.relay {
            println!(
                "  {}: {} calls, {}, {} us CPU, {} us waits",
                row.reason.as_str(),
                row.calls,
                fmt_mib(row.bytes),
                row.cpu_ns / 1000,
                row.fence_wait_ns / 1000
            );
        }
        if trace.relay_overflow.calls != 0 {
            println!(
                "Backing table overflow: {} calls, {} (included in reason totals)",
                trace.relay_overflow.calls,
                fmt_mib(trace.relay_overflow.bytes)
            );
        }
    }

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
            .map(|s| {
                s.process_peak_working_set_bytes
                    .max(s.process_working_set_bytes)
            })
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
        println!(
            "Top {} allocations by peak committed:",
            top.min(trace.top_allocations.len())
        );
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
                println!(
                    "  section {group:#x}: {} views [{}]",
                    bases.len(),
                    preview.join(", ")
                );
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

/// Phase 7a candidate ranker: parses `compared <range>: ... MB/frame` and
/// `SHR relay word` lines from a VIctory `runtime.log` and prints the priority-ranked
/// table for engineer review (never applied automatically).
fn run_candidates(log_path: &Path, top: usize) -> Result<()> {
    use std::collections::BTreeMap;
    use victory_memory::replace::{ReadbackCandidate, rank_candidates};

    let raw = std::fs::read_to_string(log_path)
        .with_context(|| format!("reading runtime log {}", log_path.display()))?;
    if log_path.extension().is_none_or(|ext| ext != "log") {
        let trace = MemoryTrace::from_json(&raw)
            .map_err(|e| anyhow::anyhow!("parsing {}: {e}", log_path.display()))?;
        println!(
            "Structured transfer candidates from {} (totals since process start)",
            log_path.display()
        );
        println!("Backing                  Calls       Bytes        CPU(ms)");
        let mut backings = trace.top_backings;
        backings.sort_by_key(|(_, row)| std::cmp::Reverse((row.cpu_ns, row.bytes)));
        for (key, row) in backings.iter().take(top) {
            println!(
                "{:#x}+{:#x}  {:>10}  {:>12}  {:>10.2}",
                key.backing_id,
                key.offset,
                row.calls,
                fmt_mib(row.bytes),
                row.cpu_ns as f64 / 1_000_000.0
            );
        }
        println!(
            "Observed transfer cost only; GPU ownership and replacement safety require review."
        );
        return Ok(());
    }
    let mut by_range: BTreeMap<String, (u64, u32)> = BTreeMap::new();

    for line in raw.lines() {
        // Example: `compared 0xd61f40000+0x200000: 5.0x/frame, 10.44 MB/frame, 0.028 MB/frame of it written back`
        if let Some(idx) = line.find("compared 0x") {
            let rest = &line[idx + "compared ".len()..];
            if let Some((range, tail)) = rest.split_once(':') {
                let mut syncs = 1u32;
                let mut bytes = 0u64;
                for part in tail.split(',') {
                    let p = part.trim();
                    if let Some(x) = p.strip_suffix("x/frame")
                        && let Ok(v) = x.trim().parse::<f64>()
                    {
                        syncs = v.round().max(1.0) as u32;
                    } else if let Some(mb) = p.strip_suffix("MB/frame")
                        && let Ok(v) = mb.trim().parse::<f64>()
                    {
                        bytes = (v * 1024.0 * 1024.0) as u64;
                    }
                }
                if bytes > 0 {
                    let entry = by_range.entry(range.trim().to_owned()).or_default();
                    entry.0 = entry.0.max(bytes);
                    entry.1 = entry.1.max(syncs);
                }
            }
        }
    }

    let mut list: Vec<ReadbackCandidate> = by_range
        .into_iter()
        .map(
            |(location, (bytes_per_frame, syncs_per_frame))| ReadbackCandidate {
                location,
                bytes_per_frame,
                syncs_per_frame,
                input_in_vram: true,
                output_gpu_only: false, // conservative until Phase 7b confirms consumer
                small_cpu_return: bytes_per_frame <= 64 * 1024,
                has_os_or_locks: false,
                complex_pointers_or_float_sensitive: false,
            },
        )
        .collect();
    rank_candidates(&mut list);

    println!("Phase 7a readback candidates from {}", log_path.display());
    println!(
        "{:<10} {:<26} {:>12} {:>10}",
        "Priority", "Range", "Peak/Frame", "Syncs/F"
    );
    println!("{}", "-".repeat(62));
    for c in list.iter().take(top) {
        println!(
            "{:<10} {:<26} {:>12} {:>10}",
            c.classify().as_str(),
            c.location,
            fmt_mib(c.bytes_per_frame),
            c.syncs_per_frame,
        );
    }
    println!(
        "\nShowing {} of {} distinct compared readback ranges (measured from log; review via Phase 7b before hooking).",
        top.min(list.len()),
        list.len()
    );
    Ok(())
}
