#!/usr/bin/env python3
"""Twice-daily status of the Seen / Unseen large evaluation (the user's request of 12/3):
at 09:00 and 21:00, a short Slack message (tools/notify_slack.sh) and the block between
<!-- seen_unseen_status:start --> and <!-- seen_unseen_status:end --> of ~/research-vault/00_現状.md
(git pull just before the edit, commit + push just after; on any git error the vault is left as it is
and the failure goes to Slack and to the log).

Numbers (all from outputs/seen_unseen_large/):
  done          v2_seen/dist/claims/<key>/done, Seen / Unseen by the root of the job in dist/jobs.txt
                (Unseen jobs: root ../v2_unseen/runs; before they are merged, 0 of 4,800)
  rate          done runs per hour over the last 3 h, 12 h and 24 h (range = min .. max)
  GPUs          workers of the V2 scheduler (dist/sched.log) + workers of the Unseen scheduler (STATUS)
  by the deadline (DEADLINE, 12/10 09:00): rough range, from the rate range; n = 24 / 32 runs take
                SLOW (1.4) times an n = 16 run; once the Unseen jobs are in the queue, Seen and Unseen
                share the runs 1 : 1 (a queue that runs out leaves its share to the other)

Usage: python3 tools/seen_unseen_status_report.py once [--dry]   |   loop   (setsid nohup, npalgpu01)
"""
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "outputs/seen_unseen_large"
DIST = BASE / "v2_seen/dist"
UNSEEN_STATUS = BASE / "unseen_sched/STATUS"
LOGDIR = BASE / "status_report"
VAULT = Path.home() / "research-vault"
NOTE = VAULT / "00_現状.md"
DEADLINE = dt.datetime(2026, 12, 10, 9, 0)
SEEN_TOTAL, UNSEEN_TOTAL, UNSEEN_N16 = 1440, 4800, 1600
UNSEEN_RUNS = BASE / "v2_unseen/runs"
# 12/4 (the user's request): the result of the two-runs-per-GPU trial (request 4 of 12/3), measured by hand
TWO_SLOT = ("1 台で 2 本の試し（12/4 01:07〜、npalgpu02 の A6000、Seen n = 24 ×4・n = 16 ×1・CS n = 16 ×2）："
            "1 時間あたりの回数は 1 本ずつの 1.10〜1.13 倍（1 本 約 785・804・502 秒 → 2 本 1,417〜1,448・1,421・873〜920 秒）で"
            " 1.4 倍に届かず見送り（slots48 = 1）。GPU は 1 本 約 9.5 GB・使用率 100 %、CPU は 1 本 1 コア。config.npy は 120 枚と一致")
TWO_SLOT_SLACK_UNTIL = dt.datetime(2026, 12, 4, 21, 30)
SLOW = 1.4
START, END = "<!-- seen_unseen_status:start", "<!-- seen_unseen_status:end -->"


def jobs():
    """key -> (part, n) for every job of dist/jobs.txt."""
    out = {}
    for line in (DIST / "jobs.txt").read_text().splitlines():
        root, tag, n, *_rest, target = line.split("|")
        part = "unseen" if root.startswith("../v2_unseen") else "seen"
        out[f"{tag}__{Path(target).stem}"] = (part, int(n))
    return out


def done_times(job_map):
    rows = []
    for f in DIST.glob("claims/*/done"):
        key = f.parent.name
        if key not in job_map:
            continue
        m = re.search(r"end=(\S+ \S+)", f.read_text())
        if m:
            rows.append((job_map[key], dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")))
    return rows


def last_field(path, name):
    try:
        line = path.read_text().strip().splitlines()[-1]
    except (OSError, IndexError):
        return None
    m = re.search(rf"{name}=(\d+)", line)
    return int(m.group(1)) if m else None


def unseen_sam3_check():
    """(T runs of the Unseen images that read the SAM 3 cache, that computed it on the spot, without a meta.json)"""
    hit = miss = none = 0
    for d in UNSEEN_RUNS.glob("T*/*/*/*_strokes_*"):
        try:
            v = json.loads((d / "meta.json").read_text()).get("cache_hit")
        except (OSError, ValueError):
            none += 1
            continue
        hit += v is True
        miss += v is not True
    return hit, miss, none


def status(now):
    job_map = jobs()
    rows = done_times(job_map)
    seen_done = sum(1 for (p, _), _t in rows if p == "seen")
    unseen_done = sum(1 for (p, _), _t in rows if p == "unseen")
    seen_by_n = {n: sum(1 for (p, nn), _t in rows if p == "seen" and nn == n) for n in (16, 24, 32)}
    unseen_in_queue = sum(1 for p, _n in job_map.values() if p == "unseen")
    rates = {h: sum(1 for _k, t in rows if now - dt.timedelta(hours=h) <= t <= now) / h for h in (3, 12, 24)}
    lo, hi = min(rates.values()), max(rates.values())
    v2_workers = last_field(DIST / "sched.log", "workers") or 0
    gen_workers = last_field(UNSEEN_STATUS, "workers") or 0
    sam3 = ""
    try:
        sam3 = UNSEEN_STATUS.read_text().split("|", 1)[1].strip()
    except (OSError, IndexError):
        pass
    sam3_done = sum(int(m.group(1)) for m in re.finditer(r"\d+/(\d+)", sam3))
    sam3_cls = "・".join(f"{c} {k}" for c, _g, k in re.findall(r"(\w+) (\d+)/(\d+)", sam3))
    hit, miss, nometa = unseen_sam3_check()
    unseen_by_n = {n: sum(1 for (p, nn), _t in rows if p == "unseen" and nn == n) for n in (16, 24, 32)}
    hours = max(0.0, (DEADLINE - now).total_seconds() / 3600)
    try:
        w = dict(x.split("=", 1) for x in (BASE / "report_wait.pid").read_text().split() if "=" in x)
        waiter = (f"12/10 09:00 の集計の待機プロセス：{w['host']} の PID {w['pid']}（`tools/seen_unseen_report.py wait`、"
                  f"setsid ＋ nohup、{w['started']} 起動）。09:00 に集計して `outputs/seen_unseen_large/report.md` を書き、Slack に知らせる")
    except (OSError, KeyError):
        waiter = "12/10 09:00 の集計の待機プロセス：なし（`outputs/seen_unseen_large/report_wait.pid` がない）"

    def project(rate):
        # 12/4: the queue alternates one Seen run (n = 24 / 32, SLOW) with one Unseen n = 16 run, then the
        # rest of whichever is left, then the Unseen n = 24 / 32 runs (SLOW); before, the Unseen n = 24 / 32
        # runs were left out of the projection
        cap = rate * hours                  # runs in n = 16 time
        seen_left = SEEN_TOTAL - seen_done
        u16_left = UNSEEN_N16 - unseen_by_n[16]
        u2432_left = UNSEEN_TOTAL - UNSEEN_N16 - unseen_by_n[24] - unseen_by_n[32]
        pairs = min(seen_left, u16_left, cap / (SLOW + 1))
        s_get, u_get = pairs, pairs
        cap -= pairs * (SLOW + 1)
        extra = min(seen_left - pairs, cap / SLOW)
        s_get += extra
        cap -= extra * SLOW
        extra = min(u16_left - pairs, cap)
        u_get += extra
        cap -= extra
        u_get += min(u2432_left, cap / SLOW)
        return seen_done + int(s_get), unseen_done + int(u_get)

    (s_lo, u_lo), (s_hi, u_hi) = project(lo), project(hi)
    return dict(now=now, seen_done=seen_done, seen_by_n=seen_by_n, unseen_done=unseen_done,
                unseen_in_queue=unseen_in_queue, rates=rates, lo=lo, hi=hi, v2_workers=v2_workers,
                gen_workers=gen_workers, sam3=sam3, sam3_done=sam3_done, hours=hours, sam3_cls=sam3_cls,
                hit=hit, miss=miss, nometa=nometa, unseen_by_n=unseen_by_n, waiter=waiter,
                s_lo=s_lo, s_hi=s_hi, u_lo=u_lo, u_hi=u_hi)


def slack_text(s):
    return (f"[大規模評価 {s['now']:%m/%d %H:%M}] Seen V2 {s['seen_done']}/{SEEN_TOTAL}"
            f"（n16 {s['seen_by_n'][16]}・n24 {s['seen_by_n'][24]}・n32 {s['seen_by_n'][32]}）、"
            f"Unseen V2・CS {s['unseen_done']}/{UNSEEN_TOTAL}（SAM 3 {s['sam3_done']}/800）\n"
            f"速さ {s['lo']:.1f}〜{s['hi']:.1f} 回/時（直近 3・12・24 時間）、GPU {s['v2_workers'] + s['gen_workers']} 台\n"
            f"12/10 09:00 までの見込み：Seen {s['s_lo']}〜{s['s_hi']}、Unseen {s['u_lo']}〜{s['u_hi']}（目安、n24・32 を含む）\n"
            f"Unseen の SAM 3：{s['sam3_cls']}。Unseen の V2 は SAM 3 が済んだ画像だけ：キャッシュを読んだ run {s['hit']}、"
            f"その場で計算した run {s['miss']}" + (f"、実行中（meta.json がまだない） {s['nometa']}" if s['nometa'] else "")
            + (f"\n{TWO_SLOT}" if s['now'] <= TWO_SLOT_SLACK_UNTIL else ""))


def vault_block(s):
    return f"""{START}（Claude Code が毎日 9:00・21:00 に書き換える、tools/seen_unseen_status_report.py） -->
- Seen / Unseen の大規模評価（[[SwiftSketch/Seen_Unseen大規模評価]]、`outputs/seen_unseen_large/`、担当は Claude Code の session0）：{s['now']:%m/%d %H:%M} 時点
  - Seen の V2：{SEEN_TOTAL:,} 回中 {s['seen_done']} 回が完了（n = 16 は {s['seen_by_n'][16]}、n = 24 は {s['seen_by_n'][24]}、n = 32 は {s['seen_by_n'][32]}）
  - Unseen：画像 800 枚は生成済み。SAM 3 は 800 枚中 {s['sam3_done']} 枚（{s['sam3']}）。V2・ControlSketch は {UNSEEN_TOTAL:,} 回中 {s['unseen_done']} 回が完了（列に入っているのは {s['unseen_in_queue']} 回）
  - Unseen の SAM 3（クラスごとの済んだ枚数）：{s['sam3_cls']}。Unseen の V2・CS（n = 16 {s['unseen_by_n'][16]}・n = 24 {s['unseen_by_n'][24]}・n = 32 {s['unseen_by_n'][32]}）のうち V2 は SAM 3 が済んだ画像だけを走らせる（`tools/seen_unseen_v2_dist_b.sh` の sam3_ready）。SAM 3 のキャッシュを読んだ run は {s['hit']}、その場で計算した run は {s['miss']}、実行中は {s['nometa']}（ControlSketch の run は SAM 3 を使わない。`v2_unseen/runs/T*/**/meta.json` の cache_hit）。キャッシュは Seen と同じコード（コミット 67e8d749267 の teacher_v2.sam3_list）で作り、config.npy で違うのは cache_dir の場所だけ
  - {TWO_SLOT}
  - {s['waiter']}
  - 速さ：{s['lo']:.1f}〜{s['hi']:.1f} 回/時（直近 3・12・24 時間の範囲、`v2_seen/dist/claims/*/done`）。使えている GPU は {s['v2_workers'] + s['gen_workers']} 台（V2 {s['v2_workers']}、生成・SAM 3 {s['gen_workers']}）
  - 締め切り（12/10 09:00、残り {s['hours']:.0f} 時間）までの見込み（目安。n = 24・32 は n = 16 の {SLOW} 倍の時間、Unseen が列に入った後は Seen と 1：1）：Seen の V2 は {s['s_lo']}〜{s['s_hi']} 回、Unseen の V2・CS は {s['u_lo']}〜{s['u_hi']} 回（n = 16 から、n = 24・32 を含む）
  - 12/3 の経緯：06:50〜09:14 に /home の停止とみられる原因で全 worker が止まった（`outputs/seen_unseen_large/stall_20261203.md`）。版の更新のために worker を止めて 7 台中 5 台を失った（[[決定と方針/作業の約束事]]）
  - 訂正（12/2 14:30）：NFS の見張りは 14:02 に止めた。確認の失敗 2 回は、見張りのスクリプトの判定の誤りとバグが原因だった（環境は正常）
{END}"""


def git(*args):
    return subprocess.run(["git", "-C", str(VAULT), *args], capture_output=True, text=True, timeout=120)


def update_vault(s, log):
    if git("status", "--porcelain", "00_現状.md").stdout.strip():
        return "00_現状.md has uncommitted changes (another AI?): not touched"
    r = git("pull", "-q", "--rebase")
    if r.returncode:
        return f"git pull failed: {r.stderr.strip()[:200]}"
    text = NOTE.read_text()
    i, j = text.find(START), text.find(END)
    if i < 0 or j < 0:
        return "markers not found in 00_現状.md"
    NOTE.write_text(text[:i] + vault_block(s) + text[j + len(END):])
    if not git("diff", "--quiet").returncode:
        return "no change"
    for args in (("add", "00_現状.md"), ("commit", "-qm", f"大規模評価の状況（{s['now']:%m/%d %H:%M}、自動）"), ("push", "-q")):
        r = git(*args)
        if r.returncode:
            if args[0] != "push":   # a push that failed keeps the commit; the next pull --rebase sends it
                git("checkout", "--", "00_現状.md")
            return f"git {args[0]} failed: {r.stderr.strip()[:200]}"
    return "pushed"


def once(dry=False):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    s = status(dt.datetime.now().replace(microsecond=0))
    text = slack_text(s)
    with open(LOGDIR / "report.log", "a") as log:
        log.write(f"=== {s['now']}\n{text}\n")
        if dry:
            print(text)
            print(vault_block(s))
            return
        vault = update_vault(s, log)
        log.write(f"vault: {vault}\n")
        if vault not in ("pushed", "no change"):
            text += f"\n（vault の更新に失敗：{vault}）"
        rc = subprocess.run([str(REPO / "tools/notify_slack.sh"), text]).returncode
        log.write(f"slack rc={rc}\n")


def loop():
    while True:
        now = dt.datetime.now()
        nxt = min(t for t in (now.replace(hour=h, minute=0, second=0, microsecond=0) + dt.timedelta(days=d)
                              for d in (0, 1) for h in (9, 21)) if t > now)
        time.sleep((nxt - now).total_seconds())
        try:
            once()
        except Exception as e:  # noqa: BLE001 - keep the loop alive, report the error
            with open(LOGDIR / "report.log", "a") as log:
                log.write(f"=== {dt.datetime.now()} ERROR {e!r}\n")
        if dt.datetime.now() > DEADLINE + dt.timedelta(days=2):
            break


if __name__ == "__main__":
    if sys.argv[1:2] == ["once"]:
        once(dry="--dry" in sys.argv)
    elif sys.argv[1:2] == ["loop"]:
        loop()
    else:
        raise SystemExit(__doc__)
