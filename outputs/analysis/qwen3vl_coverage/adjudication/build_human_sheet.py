"""Build the blinded judging sheet for a human rater.

Reads only blind_items.csv (item, element) and blind/item_XXX.png, never the
mapping, and writes one page with the images embedded, two radio buttons per
item, and a panel that shows the answers as CSV text to copy
(item, element, judgement, memo). The page cannot save files itself, because
the published (claude.ai) version runs in a frame that blocks downloads.

    human_sheet_page.html   page content for publishing as a claude.ai artifact
    human_sheet.html        the same content in a full HTML document, to open locally

The items are reshuffled and renumbered h_001..h_100, because the item_XXX
numbers of some items were quoted together with judgements in an earlier
report. h -> item_XXX goes to human_item_map_SEALED.csv, which only
tally_human.py reads.
"""

import base64
import csv
import html
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAGE = """<title>スケッチ要素の判定</title>
<style>
/* Layout: sticky progress bar, criteria card, auto-fill grid of sketch cards, CSV panel at the end. */
:root {
  --bg: #f5f6f8; --card: #ffffff; --text: #1d2024; --muted: #636a73;
  --line: #d6dae0; --accent: #2f5fd0; --on-accent: #ffffff; --yes: #1f7a4d; --no: #b03a2a; --warn: #a86400;
  --paper: #ffffff;
  --font: system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", "Yu Gothic", sans-serif;
  --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #15171a; --card: #202327; --text: #e9ebee; --muted: #a0a7b0;
    --line: #363b42; --accent: #8aa8ff; --on-accent: #10131a; --yes: #5cc28f; --no: #ff8a76; --warn: #f0b04a;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #15171a; --card: #202327; --text: #e9ebee; --muted: #a0a7b0;
  --line: #363b42; --accent: #8aa8ff; --on-accent: #10131a; --yes: #5cc28f; --no: #ff8a76; --warn: #f0b04a;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--font); font-size: 15px; line-height: 1.6; }
.bar { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 2; background: var(--bg);
  border-bottom: 1px solid var(--line); padding-block: 10px; padding-inline: 16px;
  display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; }
.bar h1 { font-size: 1.05rem; margin: 0; text-wrap: balance; }
#progress { color: var(--muted); font-variant-numeric: tabular-nums; }
#msg { color: var(--warn); }
.spacer { flex: 1; }
button { font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--card); color: var(--text); cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
button:focus-visible, .choices label:focus-within, .memo:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 2px; }
main { max-width: 1180px; margin: 0 auto; padding-block: 16px 48px; padding-inline: 16px;
  display: grid; gap: 16px; }
.intro { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; }
.intro p { margin: 0 0 4px; }
.intro ul { margin: 4px 0 0; padding-left: 1.2em; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(300px, 100%), 1fr)); gap: 16px; }
.item { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px;
  display: grid; gap: 8px; min-width: 0; }
.item.flag { border-color: var(--warn); box-shadow: 0 0 0 2px var(--warn); }
.head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.num { color: var(--muted); font-variant-numeric: tabular-nums; font-family: var(--mono); font-size: 0.85rem; }
.element { font-family: var(--mono); font-size: 1.1rem; font-weight: 700; overflow-wrap: anywhere; }
.item img { display: block; width: 100%; max-width: 100%; height: auto; aspect-ratio: 1;
  background: var(--paper); border: 1px solid var(--line); border-radius: 4px; }
.choices { display: flex; gap: 8px; }
.choices label { flex: 1; display: flex; align-items: center; justify-content: center; gap: 6px;
  border: 1px solid var(--line); border-radius: 6px; padding: 6px; cursor: pointer; user-select: none; }
.choices input { margin: 0; }
.choices label.yes:has(input:checked) { border-color: var(--yes); color: var(--yes); font-weight: 700; }
.choices label.no:has(input:checked) { border-color: var(--no); color: var(--no); font-weight: 700; }
.memo { width: 100%; font: inherit; font-size: 0.9rem; padding: 4px 8px;
  border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--text); }
.export { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px;
  display: grid; gap: 8px; min-width: 0; }
.export h2 { font-size: 1rem; margin: 0; }
.export p { margin: 0; color: var(--muted); }
.export .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
#csv { width: 100%; min-height: 14rem; font-family: var(--mono); font-size: 0.8rem; padding: 8px;
  border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--text); resize: vertical; }
#copied { color: var(--yes); }
</style>
<div class="bar">
  <h1>スケッチ要素の判定（100 件）</h1>
  <span id="progress"></span>
  <span id="msg"></span>
  <span class="spacer"></span>
  <button type="button" id="next">未回答へ移動</button>
  <button type="button" class="primary" id="show">回答を CSV で表示</button>
</div>
<main>
  <section class="intro">
    <p>各スケッチについて、示された要素が<strong>描かれているか</strong>を選んでください。</p>
    <ul>
      <li>見えている線から、その要素だと識別できれば「描かれている」。</li>
      <li>他の要素と線を共有していても、閉じた輪郭になっていなくても構いません。</li>
      <li>「この物体なら普通はある」という理由だけでは選ばないでください。不確かなら「描かれていない」。</li>
      <li>メモ欄は任意です（迷った理由など）。入力はこのブラウザに自動保存されるので、途中でやめて再開できます。</li>
      <li>終わったら「回答を CSV で表示」を押し、表示された CSV をコピーして送ってください。</li>
    </ul>
  </section>
  <div class="grid">
{items}
  </div>
  <section class="export" id="export" hidden>
    <h2>回答（CSV）</h2>
    <p id="exportnote"></p>
    <div class="row">
      <button type="button" class="primary" id="copy">コピー</button>
      <span id="copied"></span>
    </div>
    <textarea id="csv" readonly spellcheck="false" aria-label="回答の CSV"></textarea>
  </section>
</main>
<script>
const KEY = "sketch-element-judging-v1";
const items = Array.from(document.querySelectorAll(".item"));
function load() { try { return JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { return {}; } }
function store(state) { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function collect() {
  const state = {};
  for (const el of items) {
    const checked = el.querySelector("input[type=radio]:checked");
    state[el.id] = { j: checked ? checked.value : "", m: el.querySelector(".memo").value };
  }
  return state;
}
function progress() {
  const done = items.filter(el => el.querySelector("input[type=radio]:checked")).length;
  document.getElementById("progress").textContent = `回答 ${done} / ${items.length}`;
  return done;
}
function csvCell(v) { return /[",\\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v; }
function csvText(state) {
  const lines = ["item,element,judgement,memo"];
  for (const el of items) lines.push([el.id, el.dataset.element, state[el.id].j, state[el.id].m].map(csvCell).join(","));
  return lines.join("\\n") + "\\n";
}
const saved = load();
for (const el of items) {
  const s = saved[el.id];
  if (s) {
    if (s.j) { const r = el.querySelector(`input[value="${s.j}"]`); if (r) r.checked = true; }
    el.querySelector(".memo").value = s.m || "";
  }
}
document.addEventListener("input", () => {
  const state = collect();
  store(state); progress();
  for (const el of items) if (state[el.id].j) el.classList.remove("flag");
  const panel = document.getElementById("export");
  if (!panel.hidden) document.getElementById("csv").value = csvText(state);
});
document.getElementById("next").addEventListener("click", () => {
  const el = items.find(x => !x.querySelector("input[type=radio]:checked"));
  if (el) { el.scrollIntoView?.({ behavior: "smooth", block: "center" }); el.classList.add("flag"); }
  else { document.getElementById("msg").textContent = "未回答はありません"; }
});
document.getElementById("show").addEventListener("click", () => {
  const state = collect();
  const missing = items.filter(el => !state[el.id].j);
  missing.forEach(el => el.classList.add("flag"));
  document.getElementById("msg").textContent = missing.length ? `未回答 ${missing.length} 件` : "";
  document.getElementById("exportnote").textContent = missing.length
    ? `未回答が ${missing.length} 件あります（枠で表示）。このままコピーすると空欄として送られ、集計から除かれます。`
    : "全 100 件に回答済みです。コピーしてチャットに貼り付けるか、human_judgements.csv として保存してください。";
  document.getElementById("csv").value = csvText(state);
  const panel = document.getElementById("export");
  panel.hidden = false;
  panel.scrollIntoView?.({ behavior: "smooth", block: "start" });
});
document.getElementById("copy").addEventListener("click", () => {
  const area = document.getElementById("csv");
  const note = document.getElementById("copied");
  const fallback = () => { area.focus(); area.select(); note.textContent = "選択しました。Ctrl+C（⌘C）でコピーしてください"; };
  try {
    navigator.clipboard.writeText(area.value).then(() => { note.textContent = "コピーしました"; }, fallback);
  } catch (e) { fallback(); }
});
progress();
</script>
"""

DOCUMENT = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
</head>
<body>
{page}
</body>
</html>
"""

ITEM = """    <article class="item" id="{item}" data-element="{element}">
      <div class="head"><span class="num">No. {num}</span><span class="element">{element}</span></div>
      <img src="data:image/png;base64,{data}" alt="スケッチ {num}" width="512" height="512">
      <div class="choices">
        <label class="yes"><input type="radio" name="{item}" value="1">描かれている</label>
        <label class="no"><input type="radio" name="{item}" value="0">描かれていない</label>
      </div>
      <input class="memo" id="memo_{item}" type="text" placeholder="メモ（任意）" aria-label="No. {num} のメモ">
    </article>"""


def main():
    with (HERE / "blind_items.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert set(rows[0]) == {"item", "element"}, "blind list must hold only item and element"
    rng = random.Random(20261006)
    rows = rng.sample(rows, len(rows))
    parts = []
    with (HERE / "human_item_map_SEALED.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["human_item", "item"])
        for index, row in enumerate(rows, 1):
            human_item = f"h_{index:03d}"
            writer.writerow([human_item, row["item"]])
            data = base64.b64encode((HERE / "blind" / f"{row['item']}.png").read_bytes()).decode()
            parts.append(ITEM.format(item=human_item, element=html.escape(row["element"]),
                                     num=f"{index:03d}", data=data))
    page = PAGE.replace("{items}", "\n".join(parts))
    (HERE / "human_sheet_page.html").write_text(page, encoding="utf-8")
    (HERE / "human_sheet.html").write_text(DOCUMENT.replace("{page}", page), encoding="utf-8")
    print(f"{len(parts)} items, {(HERE / 'human_sheet_page.html').stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
