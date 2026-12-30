//! `tet` — CLI for JSON queries and foreign-format conversion.
//!
//! Command bodies live in [`src/bin/tet/`](tet/) (separate source files). Cargo only
//! builds `tet.rs` as the binary; siblings under `src/bin/` would become extra binaries.

#[path = "tet/args.rs"]
mod args;
#[path = "tet/convert.rs"]
mod convert;
#[path = "tet/export.rs"]
mod export;
#[path = "tet/info.rs"]
mod info;
#[path = "tet/package_ops.rs"]
mod package_ops;
#[path = "tet/qhist.rs"]
mod qhist;
#[path = "tet/query.rs"]
mod query;
#[path = "tet/repair.rs"]
mod repair;
#[path = "tet/run.rs"]
mod run;
#[path = "tet/semantics.rs"]
mod semantics;
#[path = "tet/util.rs"]
mod util;
#[path = "tet/verify.rs"]
mod verify;
#[path = "tet/worker.rs"]
mod worker;

use std::process::ExitCode;

use clap::Parser;
use tetration::query::parse_query_text;

use args::{Cli, Commands};
use convert::run_convert;
use export::run_export;
use info::{InfoOutputMode, InfoRunOpts, run_info};
use package_ops::{
    GcOpts, IngestOpts, PackOpts, PublishOpts, run_compact, run_gc, run_ingest, run_pack,
    run_publish,
};
use qhist::run_qhist;
use query::{QueryRunOpts, run_query};
use repair::{RepairRunOpts, run_repair};
use run::{RunCmdOpts, run_run};
use semantics::run_semantics;
use util::{cli_error, query_input_format, read_query_payload, resolve_stdout};
use verify::{VerifyOutputMode, VerifyRunOpts, run_verify};
use worker::run_worker;

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Semantics(args) => run_semantics(args.cmd),
        Commands::Worker { job } => run_worker(job),
        Commands::Run {
            job,
            dry_run,
            root,
            json,
        } => run_run(RunCmdOpts {
            job,
            dry_run,
            root,
            json,
        }),
        cmd @ (Commands::Info { .. }
        | Commands::Query { .. }
        | Commands::Qhist(_)
        | Commands::Verify { .. }
        | Commands::Repair { .. }) => run_read(cmd),
        cmd => run_write(cmd),
    }
}

fn run_read(cmd: Commands) -> Result<(), String> {
    match cmd {
        Commands::Info {
            path,
            json,
            quiet,
            all,
            layout,
            execution,
            datasets,
            chunks,
            show_footer_history,
            limit,
            dataset,
            grep,
            metadata,
        } => run_info(InfoRunOpts {
            path,
            output: if json {
                InfoOutputMode::Json
            } else if quiet {
                InfoOutputMode::Quiet
            } else {
                InfoOutputMode::Text
            },
            sections: InfoRunOpts::sections_from_flags(
                all,
                layout,
                execution,
                datasets,
                chunks,
                show_footer_history,
            ),
            limit,
            dataset,
            grep,
            metadata,
        }),
        Commands::Query {
            query,
            tet,
            execute,
            format,
            quiet,
            preview,
            spill_allow,
            device,
            serve,
        } => run_query_cmd(QueryCli {
            query,
            tet,
            execute,
            format,
            quiet,
            preview,
            spill_allow,
            device,
            serve,
        }),
        Commands::Qhist(args) => run_qhist(args.cmd, args.clear),
        Commands::Verify {
            path,
            json,
            quiet,
            repair,
            deep,
        } => run_verify(&VerifyRunOpts {
            path,
            output: if json {
                VerifyOutputMode::Json
            } else if quiet {
                VerifyOutputMode::Quiet
            } else {
                VerifyOutputMode::Text
            },
            repair,
            deep,
        }),
        Commands::Repair {
            path,
            json,
            dry_run,
            apply,
        } => run_repair(&RepairRunOpts {
            path,
            json,
            dry_run,
            apply,
        }),
        Commands::Export { .. }
        | Commands::Convert { .. }
        | Commands::Index { .. }
        | Commands::Ingest { .. }
        | Commands::Publish { .. }
        | Commands::Compact { .. }
        | Commands::Pack { .. }
        | Commands::Gc { .. }
        | Commands::Semantics(_)
        | Commands::Run { .. }
        | Commands::Worker { .. } => unreachable!("read commands only"),
    }
}

struct QueryCli {
    query: Option<String>,
    tet: Option<std::path::PathBuf>,
    execute: bool,
    format: args::QueryStdoutFormat,
    quiet: bool,
    preview: Option<usize>,
    spill_allow: Vec<std::path::PathBuf>,
    device: Option<String>,
    serve: bool,
}

fn run_query_cmd(q: QueryCli) -> Result<(), String> {
    let stdout = resolve_stdout(q.quiet, q.format);
    if q.serve {
        return query::run_query_serve(query::QueryServeOpts {
            tet: q.tet,
            stdout,
            preview: q.preview,
            spill_allow: q.spill_allow,
            device: q.device,
        });
    }
    let (raw, path_hint) = read_query_payload(q.query.as_deref()).map_err(cli_error)?;
    let trimmed = raw.trim();
    let format = query_input_format(path_hint.as_deref(), trimmed);
    let doc = parse_query_text(trimmed, format).map_err(cli_error)?;
    run_query(QueryRunOpts {
        doc,
        tet: q.tet,
        execute: q.execute,
        stdout,
        preview: q.preview,
        spill_allow: q.spill_allow,
        device: q.device,
        record_history: true,
    })
}

fn run_write(cmd: Commands) -> Result<(), String> {
    match cmd {
        Commands::Export { input, output } => run_export(&input, &output),
        Commands::Convert {
            input,
            output,
            jobs,
            strict,
            chunk_mib,
        } => run_convert(&input, &output, jobs, strict, chunk_mib),
        Commands::Index { path, clear, quiet } => run_index(&path, clear, quiet),
        Commands::Ingest {
            inputs,
            out,
            jobs,
            create: _, // redundant: a missing package is always created
            quiet,
        } => run_ingest(&IngestOpts {
            inputs,
            out,
            jobs,
            quiet,
        }),
        Commands::Publish {
            package,
            generation,
            parts,
            abort,
            dry_run,
            replace,
            drop,
            quiet,
        } => run_publish(&PublishOpts {
            package,
            generation,
            parts,
            abort,
            dry_run,
            replace,
            drop,
            quiet,
        }),
        Commands::Compact {
            package,
            generation,
            parts,
            replace,
            drop,
            quiet,
        } => run_compact(&PublishOpts {
            package,
            generation,
            parts,
            abort: false,
            dry_run: false,
            replace,
            drop,
            quiet,
        }),
        Commands::Pack {
            package,
            output,
            generation,
            remove_package,
            quiet,
        } => run_pack(&PackOpts {
            package,
            output,
            generation,
            remove_package,
            quiet,
        }),
        Commands::Gc {
            target,
            apply,
            protect_generation,
            quiet,
        } => run_gc(&GcOpts {
            target,
            apply,
            protect_generation,
            quiet,
        }),
        Commands::Info { .. }
        | Commands::Query { .. }
        | Commands::Qhist(_)
        | Commands::Verify { .. }
        | Commands::Repair { .. }
        | Commands::Semantics(_)
        | Commands::Run { .. }
        | Commands::Worker { .. } => unreachable!("write commands only"),
    }
}

fn run_index(path: &std::path::Path, clear: bool, quiet: bool) -> Result<(), String> {
    if clear {
        tetration::catalog::clear_embedded_indexes(path).map_err(cli_error)?;
        if !quiet {
            println!("cleared embedded ZONE/INDEX → {}", path.display());
        }
        return Ok(());
    }
    let embedded = tetration::catalog::embed_indexes_in_tet(
        path,
        tetration::catalog::EMBEDDED_STANDALONE_GENERATION,
    )
    .map_err(cli_error)?;
    if !quiet {
        let index = if embedded.secondary_index.bytes.is_some() {
            "INDEX present"
        } else {
            "INDEX omitted"
        };
        let sha =
            if embedded.packed_sha256 == tetration::catalog::STANDALONE_PACKED_SHA256_PLACEHOLDER {
                "standalone".to_owned()
            } else {
                embedded.packed_sha256[..12.min(embedded.packed_sha256.len())].to_owned()
            };
        println!(
            "embedded ZONE + {index} → {} (packed_sha256={sha})",
            path.display()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
