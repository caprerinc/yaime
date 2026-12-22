#!/usr/bin/env node
/**
 * Compare YAIME baseline vs neural reranker / converter across benchmark corpora.
 *
 * Runs `./target/release/yaime-cli bench` with and without `--reranker <GGUF>`,
 * parses PASS/FAIL/WYSIWYG/latency output, computes regressions & improvements,
 * prints a summary table, and writes optional Markdown and JSON reports.
 */
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const DEFAULT_CORPORA = [
  "data/eval_corpus.tsv",
  "data/heldout_eval.tsv",
  "data/agent_notation.tsv",
];

function parseArgs(argv) {
  const opts = {
    cli: "./target/release/yaime-cli",
    dict: "",
    overlay: "",
    reranker: "",
    corpora: [],
    outMd: "",
    outJson: "",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--cli" && i + 1 < argv.length) opts.cli = argv[++i];
    else if (a === "--dict" && i + 1 < argv.length) opts.dict = argv[++i];
    else if (a === "--overlay" && i + 1 < argv.length) opts.overlay = argv[++i];
    else if (a === "--reranker" && i + 1 < argv.length) opts.reranker = argv[++i];
    else if (a === "--corpus" && i + 1 < argv.length) opts.corpora.push(argv[++i]);
    else if (a === "--out-md" && i + 1 < argv.length) opts.outMd = argv[++i];
    else if (a === "--out-json" && i + 1 < argv.length) opts.outJson = argv[++i];
    else if (a === "--help" || a === "-h") {
      console.log(
        [
          "Usage: node scripts/bench-neural-compare.mjs \\",
          "  --reranker PATH [--dict PATH] [--overlay PATH] \\",
          "  [--corpus TSV ...] [--cli PATH] [--out-md PATH] [--out-json PATH]",
        ].join("\n"),
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown or incomplete argument: ${a}`);
    }
  }
  return opts;
}

export function parseBenchOutput(stdout) {
  const lines = stdout.split(/\r?\n/);
  const cases = [];
  const wysiwygWarnings = [];
  const categories = {};
  let rerankerBanner = "";
  let totalPassed = 0;
  let totalCases = 0;
  let totalPct = 0;
  let keystrokeLatency = { p50: 0, p95: 0, p99: 0, max: 0 };
  let enterLatency = { p50: 0, p95: 0, max: 0 };
  let idleRerankLatency = null;
  let inCategorySummary = false;

  for (const line of lines) {
    if (line.startsWith("Reranker: ")) {
      rerankerBanner = line.slice("Reranker: ".length).trim();
      continue;
    }

    const warnMatch = line.match(
      /^WARN WYSIWYG \[([^\]]+)\] '(.+?)': preedit='(.*)' != commit='(.*)'$/,
    );
    if (warnMatch) {
      wysiwygWarnings.push({
        category: warnMatch[1],
        input: warnMatch[2],
        preedit: warnMatch[3],
        commit: warnMatch[4],
      });
      continue;
    }

    const passMatch = line.match(/^PASS \[([^\]]+)\] '(.+?)' -> '(.*)'$/);
    if (passMatch) {
      cases.push({
        index: cases.length,
        passed: true,
        category: passMatch[1],
        input: passMatch[2],
        got: passMatch[3],
        expected: passMatch[3],
        notes: "",
      });
      continue;
    }

    const failMatch = line.match(
      /^FAIL \[([^\]]+)\] '(.+?)' -> got '(.*)' \| expected '(.*)' \((.*)\)$/,
    );
    if (failMatch) {
      cases.push({
        index: cases.length,
        passed: false,
        category: failMatch[1],
        input: failMatch[2],
        got: failMatch[3],
        expected: failMatch[4],
        notes: failMatch[5],
      });
      continue;
    }

    if (line.trim() === "--- Category Summary ---") {
      inCategorySummary = true;
      continue;
    }
    if (inCategorySummary) {
      const catMatch = line.match(/^\s+(\S+)\s+(\d+)\/(\d+)\s+\(([0-9.]+)%\)$/);
      if (catMatch) {
        categories[catMatch[1]] = {
          passed: Number(catMatch[2]),
          total: Number(catMatch[3]),
          pct: Number(catMatch[4]),
        };
        continue;
      }
      if (line.trim() !== "") {
        inCategorySummary = false;
      }
    }

    const totalMatch = line.match(/^TOTAL:\s+(\d+)\/(\d+)\s+\(([0-9.]+)%\)$/);
    if (totalMatch) {
      totalPassed = Number(totalMatch[1]);
      totalCases = Number(totalMatch[2]);
      totalPct = Number(totalMatch[3]);
      continue;
    }

    const ksMatch = line.match(
      /^KEYSTROKE LATENCY:\s+p50=(\d+) us \| p95=(\d+) us \| p99=(\d+) us \| max=(\d+) us$/,
    );
    if (ksMatch) {
      keystrokeLatency = {
        p50: Number(ksMatch[1]),
        p95: Number(ksMatch[2]),
        p99: Number(ksMatch[3]),
        max: Number(ksMatch[4]),
      };
      continue;
    }

    const enterMatch = line.match(
      /^ENTER LATENCY:\s+p50=(\d+) us \| p95=(\d+) us \| max=(\d+) us$/,
    );
    if (enterMatch) {
      enterLatency = {
        p50: Number(enterMatch[1]),
        p95: Number(enterMatch[2]),
        max: Number(enterMatch[3]),
      };
      continue;
    }

    const rrMatch = line.match(
      /^IDLE RERANK LATENCY:\s+p50=(\d+) us \| p95=(\d+) us \| max=(\d+) us \(count=(\d+), wysiwyg_mismatches=(\d+)\)$/,
    );
    if (rrMatch) {
      idleRerankLatency = {
        p50: Number(rrMatch[1]),
        p95: Number(rrMatch[2]),
        max: Number(rrMatch[3]),
        count: Number(rrMatch[4]),
        wysiwygMismatches: Number(rrMatch[5]),
      };
    }
  }

  return {
    rerankerBanner,
    cases,
    wysiwygWarnings,
    categories,
    totalPassed,
    totalCases,
    totalPct,
    keystrokeLatency,
    enterLatency,
    idleRerankLatency,
  };
}

function runBench(cliPath, corpusPath, opts, withReranker) {
  const args = ["bench", "--corpus", corpusPath, "--allow-fail"];
  if (opts.dict) args.push("--dict", opts.dict);
  if (opts.overlay) args.push("--overlay", opts.overlay);
  if (withReranker && opts.reranker) args.push("--reranker", opts.reranker);
  const stdout = execFileSync(cliPath, args, {
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  return parseBenchOutput(stdout);
}

function diffCorpus(corpusPath, base, neural) {
  const improvements = [];
  const regressions = [];
  const nCases = Math.min(base.cases.length, neural.cases.length);
  for (let i = 0; i < nCases; i += 1) {
    const b = base.cases[i];
    const n = neural.cases[i];
    if (!b.passed && n.passed) {
      improvements.push({
        category: n.category,
        input: n.input,
        baseGot: b.got,
        expected: n.expected,
      });
    } else if (b.passed && !n.passed) {
      regressions.push({
        category: n.category,
        input: n.input,
        expected: b.expected,
        neuralGot: n.got,
      });
    }
  }
  const deltaCases = neural.totalPassed - base.totalPassed;
  const deltaPct = Number((neural.totalPct - base.totalPct).toFixed(2));
  return {
    corpus: corpusPath,
    baseline: base,
    neural,
    deltaCases,
    deltaPct,
    improvements,
    regressions,
  };
}

function formatSummaryTable(rows) {
  const header = [
    "Corpus",
    "Baseline",
    "Neural",
    "Delta",
    "+Fixed",
    "-Regress",
    "WYSIWYG",
    "Enter p50/p95(us)",
    "Rerank p50/p95(us)",
  ];
  const lines = [header.join(" | "), header.map(() => "---").join(" | ")];
  for (const r of rows) {
    const bStr = `${r.baseline.totalPassed}/${r.baseline.totalCases} (${r.baseline.totalPct.toFixed(1)}%)`;
    const nStr = `${r.neural.totalPassed}/${r.neural.totalCases} (${r.neural.totalPct.toFixed(1)}%)`;
    const dSign = r.deltaCases >= 0 ? "+" : "";
    const dStr = `${dSign}${r.deltaCases} (${dSign}${r.deltaPct.toFixed(1)}pp)`;
    const wys = r.neural.idleRerankLatency
      ? String(r.neural.idleRerankLatency.wysiwygMismatches)
      : String(r.neural.wysiwygWarnings.length);
    const enterStr = `${r.neural.enterLatency.p50}/${r.neural.enterLatency.p95}`;
    const rrStr = r.neural.idleRerankLatency
      ? `${r.neural.idleRerankLatency.p50}/${r.neural.idleRerankLatency.p95}`
      : "n/a";
    lines.push(
      [
        r.corpus,
        bStr,
        nStr,
        dStr,
        String(r.improvements.length),
        String(r.regressions.length),
        wys,
        enterStr,
        rrStr,
      ].join(" | "),
    );
  }
  return lines.join("\n");
}

function renderMarkdown(rows, opts) {
  const parts = [
    "# YAIME Baseline vs Neural Benchmark Comparison",
    "",
    `- **CLI**: \`${opts.cli}\``,
    `- **Dict**: \`${opts.dict || "default (build/yaime.dict or embedded mini)"}\``,
    `- **Overlay**: \`${opts.overlay || "none"}\``,
    `- **Reranker**: \`${opts.reranker}\``,
    "",
    "| Corpus | Baseline | Neural | Delta | +Fixed | -Regress | WYSIWYG Mismatches | Enter p50/p95 (us) | Idle Rerank p50/p95 (us) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ];
  for (const r of rows) {
    const bStr = `${r.baseline.totalPassed}/${r.baseline.totalCases} (${r.baseline.totalPct.toFixed(1)}%)`;
    const nStr = `${r.neural.totalPassed}/${r.neural.totalCases} (${r.neural.totalPct.toFixed(1)}%)`;
    const dSign = r.deltaCases >= 0 ? "+" : "";
    const dStr = `${dSign}${r.deltaCases} (${dSign}${r.deltaPct.toFixed(1)}pp)`;
    const wys = r.neural.idleRerankLatency
      ? r.neural.idleRerankLatency.wysiwygMismatches
      : r.neural.wysiwygWarnings.length;
    const enterStr = `${r.neural.enterLatency.p50} / ${r.neural.enterLatency.p95}`;
    const rrStr = r.neural.idleRerankLatency
      ? `${r.neural.idleRerankLatency.p50} / ${r.neural.idleRerankLatency.p95}`
      : "n/a";
    parts.push(
      `| \`${r.corpus}\` | ${bStr} | ${nStr} | ${dStr} | ${r.improvements.length} | ${r.regressions.length} | ${wys} | ${enterStr} | ${rrStr} |`,
    );
  }

  for (const r of rows) {
    if (r.improvements.length > 0) {
      parts.push("", `## Improvements in \`${r.corpus}\` (${r.improvements.length})`, "");
      for (const item of r.improvements) {
        parts.push(
          `- \`[${item.category}]\` \`${item.input}\`: \`${item.baseGot}\` -> \`${item.expected}\``,
        );
      }
    }
    if (r.regressions.length > 0) {
      parts.push("", `## Regressions in \`${r.corpus}\` (${r.regressions.length})`, "");
      for (const item of r.regressions) {
        parts.push(
          `- \`[${item.category}]\` \`${item.input}\`: expected \`${item.expected}\`, got \`${item.neuralGot}\``,
        );
      }
    }
  }
  parts.push("");
  return parts.join("\n");
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!opts.reranker) {
    throw new Error("Missing required --reranker PATH");
  }
  const cliPath = resolve(opts.cli);
  if (!existsSync(cliPath)) {
    throw new Error(
      `yaime-cli binary not found at ${cliPath}. Run: cargo build --release -p yaime-cli`,
    );
  }
  if (!existsSync(resolve(opts.reranker))) {
    throw new Error(`Reranker GGUF not found at ${opts.reranker}`);
  }

  const corpora =
    opts.corpora.length > 0
      ? opts.corpora
      : DEFAULT_CORPORA.filter((p) => existsSync(resolve(p)));
  if (corpora.length === 0) {
    throw new Error("No evaluation corpora found; pass --corpus TSV");
  }

  const results = [];
  for (const corpus of corpora) {
    const base = runBench(cliPath, corpus, opts, false);
    const neural = runBench(cliPath, corpus, opts, true);
    results.push(diffCorpus(corpus, base, neural));
  }

  console.log("\n=== YAIME Baseline vs Neural Comparison ===");
  console.log(formatSummaryTable(results));

  if (opts.outMd) {
    const mdPath = resolve(opts.outMd);
    mkdirSync(dirname(mdPath), { recursive: true });
    writeFileSync(mdPath, renderMarkdown(results, opts), "utf8");
    console.log(`Wrote Markdown report: ${opts.outMd}`);
  }
  if (opts.outJson) {
    const jsonPath = resolve(opts.outJson);
    mkdirSync(dirname(jsonPath), { recursive: true });
    const payload = {
      generatedAt: new Date().toISOString(),
      cli: opts.cli,
      dict: opts.dict || null,
      overlay: opts.overlay || null,
      reranker: opts.reranker,
      corpora: results,
    };
    writeFileSync(jsonPath, JSON.stringify(payload, null, 2) + "\n", "utf8");
    console.log(`Wrote JSON report: ${opts.outJson}`);
  }
}

const isMain = process.argv[1] && resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname);
if (isMain) {
  try {
    main();
  } catch (err) {
    console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  }
}
