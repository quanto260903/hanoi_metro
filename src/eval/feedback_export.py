"""
Xuất góp ý của người dùng thử ("Câu trả lời có đúng ý bạn không?") từ MongoDB của LibreChat ra CSV để xem và làm bộ câu hỏi đo.

    python -m src.eval.feedback_export [--tu 2026-12-17] [--db LibreChat] [--kem-nguoi] [--ra data/gop_y/gop_y.csv]

CHỈ đọc tin nhắn mà người dùng đã bấm góp ý và câu hỏi ngay trước nó; không đọc hội thoại khác. Người góp ý chỉ được ghi khi có
--kem-nguoi. Chạy trên máy có Docker chứa container MongoDB của LibreChat.
"""

import argparse
import csv
import json
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List

COLUMNS = ["thoi_gian", "danh_gia", "cau_hoi", "cau_tra_loi", "mong_muon", "model", "ma_tin_nhan"]
RATINGS = {"thumbsUp": "Đúng ý", "thumbsDown": "Chưa đúng"}
SCRIPT = """
const q = {feedback: {$ne: null}, endpoint: %(endpoint)s};
if (%(since)s) q.createdAt = {$gte: new Date(%(since)s)};
const pick = {_id: 0, messageId: 1, parentMessageId: 1, user: 1, text: 1, content: 1, model: 1, feedback: 1, createdAt: 1};
const rows = db.messages.find(q, pick).sort({createdAt: 1}).toArray().map((m) => {
  const asked = db.messages.findOne({messageId: m.parentMessageId, user: m.user}, {_id: 0, text: 1, content: 1});
  let who = '';
  if (%(people)s) {
    const u = db.users.findOne({_id: ObjectId.isValid(m.user) ? new ObjectId(m.user) : m.user}, {email: 1});
    who = u ? u.email : '';
  }
  return {...m, asked, who};
});
print(JSON.stringify(rows));
"""


def message_text(message: Dict) -> str:
    """Chữ của một tin nhắn: trường text, hoặc các phần chữ trong content (LibreChat lưu theo một trong hai cách)."""
    if not message:
        return ""
    if message.get("text"):
        return message["text"].strip()
    parts = []
    for part in message.get("content") or []:
        text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
        parts.append(text.get("value", "") if isinstance(text, dict) else text or "")
    return "\n".join(p for p in parts if p).strip()


def _cell(value: str) -> str:
    """Chữ người dùng gõ bắt đầu bằng = + - @ thì Excel coi là công thức: thêm dấu nháy đơn phía trước."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def to_rows(messages: Iterable[Dict], people: bool = False) -> List[Dict[str, str]]:
    out = []
    for m in messages:
        fb = m.get("feedback") or {}
        row = {"thoi_gian": str(m.get("createdAt") or "")[:19].replace("T", " "), "danh_gia": RATINGS.get(fb.get("rating"), ""),
               "cau_hoi": message_text(m.get("asked") or {}), "cau_tra_loi": message_text(m), "mong_muon": (fb.get("text") or "").strip(),
               "model": m.get("model") or "", "ma_tin_nhan": m.get("messageId") or ""}
        if people:
            row["nguoi"] = m.get("who") or ""
        out.append({k: _cell(v) for k, v in row.items()})
    return out


def read_messages(container: str, db: str, endpoint: str, since: str = "", people: bool = False) -> List[Dict]:
    script = SCRIPT % {"endpoint": json.dumps(endpoint), "since": json.dumps(since), "people": json.dumps(people)}
    done = subprocess.run(["docker", "exec", "-i", container, "mongosh", "--quiet", db, "--eval", script],
                          capture_output=True, encoding="utf-8", timeout=300)
    if done.returncode:
        raise RuntimeError(f"Không đọc được MongoDB trong container {container}: {done.stderr.strip()[:300]}")
    return json.loads(done.stdout)


def main() -> None:
    p = argparse.ArgumentParser(description="Xuất góp ý của người dùng thử ra CSV")
    p.add_argument("--tu", default="", help="chỉ lấy câu trả lời từ ngày này (YYYY-MM-DD, giờ UTC)")
    p.add_argument("--db", default="LibreChat")
    p.add_argument("--container", default="chat-mongodb")
    p.add_argument("--endpoint", default="Hanoi Metro")
    p.add_argument("--kem-nguoi", action="store_true", help="ghi thêm email người góp ý")
    p.add_argument("--ra", type=Path, default=Path("data/gop_y") / f"gop_y_{date.today():%Y%m%d}.csv")
    a = p.parse_args()
    since = date.fromisoformat(a.tu).isoformat() if a.tu else ""
    rows = to_rows(read_messages(a.container, a.db, a.endpoint, since, a.kem_nguoi), a.kem_nguoi)
    a.ra.parent.mkdir(parents=True, exist_ok=True)
    with a.ra.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS + (["nguoi"] if a.kem_nguoi else []))
        w.writeheader()
        w.writerows(rows)
    count = Counter(r["danh_gia"] for r in rows)
    print(f"{len(rows)} góp ý ({count['Đúng ý']} đúng ý, {count['Chưa đúng']} chưa đúng, "
          f"{sum(bool(r['mong_muon']) for r in rows)} có ghi câu trả lời mong muốn) → {a.ra}")


if __name__ == "__main__":
    main()
