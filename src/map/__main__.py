"""
Hanoi Metro AI Agent - Bản đồ thực thể: dòng lệnh (không gọi API).

  python -m src.map dung [--limit N] [--doc DOC_ID]     dựng / dựng lại bản đồ từ dữ liệu đã trích
  python -m src.map thong-ke                            số thực thể theo loại, số cạnh theo vai trò
  python -m src.map tim "Sở GTVT"                       tên → thực thể → số văn bản theo vai trò
  python -m src.map xuat [--loai co_quan] [--out F]     xuất danh sách thực thể để người duyệt gộp trùng
  python -m src.map gop <ma_nguon> <ma_dich> --nguoi <email>      gộp hai thực thể trùng (nguồn duyet)
  python -m src.map them-ten <entity_id> "<cách viết>" --nguoi <email>   thêm cách viết khác (nguồn duyet)
  python -m src.map cho-duyet [--tat-ca]                viết tắt người dùng xác nhận khi được hỏi lại, chờ duyệt
  python -m src.map duyet-ten <ma> --nguoi <email> [--thuc-the <entity_id> | --nghia "<nghĩa>"]
                                                        duyệt (có thể sửa nghĩa) → dùng chung cho mọi người
  python -m src.map tu-choi-ten <ma> --nguoi <email> [--ly-do "..."]
"""

import argparse
import csv
import json
import sys
from pathlib import Path


def _map_dir(settings) -> Path:
    map_dir = settings.retrieval.map_config_dir
    return map_dir if map_dir.is_absolute() else settings.project_root / map_dir


def _catalog(settings):
    from src.access.policy import load_policy
    from src.map.catalog import load_catalog
    cfg_dir = Path(settings.agent.access_config_dir)
    policy = load_policy(cfg_dir if cfg_dir.is_absolute() else settings.project_root / cfg_dir, enabled=False)
    map_dir = settings.retrieval.map_config_dir
    return load_catalog(map_dir if map_dir.is_absolute() else settings.project_root / map_dir, policy.departments)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Bản đồ thực thể (bảng entities, entity_aliases, doc_entities)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("dung", help="Dựng bản đồ từ dữ liệu đã trích (không gọi API)")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--doc", default="")
    sub.add_parser("thong-ke")
    s = sub.add_parser("tim")
    s.add_argument("ten")
    s = sub.add_parser("xuat")
    s.add_argument("--loai", default="co_quan")
    s.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("goi-y-gop", help="Gợi ý gộp tên cơ quan trùng / loại tên không phải cơ quan → Excel để duyệt")
    s.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("ap-dung-gop", help="Áp các dòng đã điền Quyết định (gộp/loại) trong file rà soát")
    s.add_argument("--file", type=Path, required=True)
    s.add_argument("--nguoi", required=True, help="Email người duyệt")
    s.add_argument("--thu", action="store_true", help="Chỉ đếm, không ghi")
    s = sub.add_parser("gop")
    s.add_argument("nguon")
    s.add_argument("dich")
    s.add_argument("--nguoi", required=True, help="Email người duyệt (ghi vào nguoi_duyet)")
    s = sub.add_parser("them-ten")
    s.add_argument("entity_id")
    s.add_argument("ten")
    s.add_argument("--nguoi", required=True)
    s = sub.add_parser("cho-duyet", help="Viết tắt người dùng đã xác nhận khi được hỏi lại")
    s.add_argument("--tat-ca", action="store_true", help="Hiện cả mục đã duyệt / từ chối")
    s = sub.add_parser("duyet-ten")
    s.add_argument("ma")
    s.add_argument("--nguoi", required=True)
    fix = s.add_mutually_exclusive_group()
    fix.add_argument("--thuc-the", default="", help="Sửa: viết tắt này là tên của thực thể này")
    fix.add_argument("--nghia", default="", help="Sửa: viết tắt này có nghĩa đầy đủ này (ghi vào từ điển viết tắt)")
    s = sub.add_parser("tu-choi-ten")
    s.add_argument("ma")
    s.add_argument("--nguoi", required=True)
    s.add_argument("--ly-do", default="")
    args = ap.parse_args(argv)

    from src.config import settings
    if args.cmd in ("cho-duyet", "duyet-ten", "tu-choi-ten"):
        return _review(args, settings)
    from src.runtime import build_runtime
    from src.store.base import NGUON_DUYET, Filters
    rt = build_runtime()
    store = rt.store

    if args.cmd == "dung":
        from src.map.build import build_map
        docs, _ = store.list_documents(Filters(), limit=1_000_000)
        if args.doc:
            docs = [d for d in docs if d.doc_id == args.doc.lower()]
        if args.limit:
            docs = docs[:args.limit]
        stats = build_map(store, docs, _catalog(settings))
        print("Kết quả:", dict(stats))
        print("Bản đồ:", json.dumps(store.map_stats(), ensure_ascii=False))
        return 0
    if args.cmd == "thong-ke":
        print(json.dumps(store.map_stats(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "tim":
        from src.map.lookup import EntityMap
        found = EntityMap(store).lookup(args.ten)
        print(json.dumps(found, ensure_ascii=False, indent=2) if found else "Không có thực thể nào khớp tên này.")
        return 0
    if args.cmd == "goi-y-gop":
        from src.map import review
        ents = store.entities(loai=["co_quan"])
        counts = {e: sum(store.entity_doc_counts(e).values()) for e in ents}
        catalog_ids = [e.entity_id for e in _catalog(settings).entities if e.loai == "co_quan"]
        rows = review.suggest([(e.entity_id, e.ten_chuan) for e in ents.values()], counts, catalog_ids)
        out = args.out or settings.project_root / "data/map/ra_soat_co_quan.xlsx"
        review.write_xlsx(out, rows)
        print(f"Đã ghi {len(rows)} gợi ý ({sum(r.action == 'gop' for r in rows)} gộp, "
              f"{sum(r.action == 'loai' for r in rows)} loại) vào {out}. Cán bộ điền cột Quyết định rồi chạy ap-dung-gop.")
        return 0
    if args.cmd == "ap-dung-gop":
        from src.map import review
        decisions = review.read_decisions(args.file)
        live = store.entities([x[1] for x in decisions] + [x[2] for x in decisions if x[0] == "gop"])
        done, skipped, denied = 0, [], []
        for kind, src, other in decisions:
            if src not in live or (kind == "gop" and other not in live):
                skipped.append(src)
                continue
            if args.thu:
                done += 1
                continue
            if kind == "gop":
                store.merge_entities(src, other, args.nguoi)
            else:
                store.retire_entity(src, args.nguoi)
                denied.append(live[src].ten_chuan)
            done += 1
        if denied:
            review.add_deny(_map_dir(settings), denied)
        print(f"{'Sẽ áp' if args.thu else 'Đã áp'} {done} dòng; bỏ qua {len(skipped)} dòng (thực thể đã gộp/loại trước đó hoặc mã sai).")
        return 0
    if args.cmd == "xuat":
        out = args.out or settings.project_root / f"data/map/thuc_the_{args.loai}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        entities = store.entities(loai=[args.loai])
        with out.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["entity_id", "ten_chuan", "ma", "cha_id", "so_van_ban", "gop_vao"])
            for e in sorted(entities.values(), key=lambda e: e.ten_chuan):
                w.writerow([e.entity_id, e.ten_chuan, e.ma, e.cha_id, sum(store.entity_doc_counts(e.entity_id).values()), ""])
        print(f"Đã ghi {len(entities)} thực thể vào {out}. Cột gop_vao: entity_id đích nếu trùng (gộp bằng lệnh gop).")
        return 0
    if args.cmd == "gop":
        have = store.entities([args.nguon, args.dich])
        if len(have) != 2:
            print("Không thấy một trong hai thực thể (hoặc đã gộp trước đó).")
            return 1
        store.merge_entities(args.nguon, args.dich, args.nguoi)
        print(f"Đã gộp {args.nguon} → {args.dich}.")
        return 0
    if args.cmd == "them-ten":
        if not store.entities([args.entity_id]):
            print("Không có thực thể này.")
            return 1
        store.add_alias(args.ten, args.entity_id, NGUON_DUYET, args.nguoi)
        print(f"Đã thêm cách viết '{args.ten}' cho {args.entity_id}.")
        return 0
    return 2


def _review(args, settings) -> int:
    """Duyệt sổ cách viết từ hỏi lại; chỉ mở kho văn bản khi cần ghi cách viết vào bản đồ."""
    from src.map.clarify import CHO_DUYET, DA_DUYET, THUC_THE, TU_CHOI, VIET_TAT, TermReview
    review = TermReview(settings.retrieval.term_review_path)
    if args.cmd == "cho-duyet":
        items = review.items(None if args.tat_ca else CHO_DUYET)
        if not items:
            print("Không có mục nào chờ duyệt.")
            return 0
        for i in sorted(items, key=lambda i: (-i["so_lan"], i["tu"])):
            kind = "tên thực thể" if i["loai"] == THUC_THE else "nghĩa"
            print(f"[{i['ma']}] {i['tu']} → {i['ten_dich']} ({kind}: {i['dich']}) | {i['so_lan']} lần, "
                  f"{len(i['nguoi_xac_nhan'])} người | {i['trang_thai']} | {i.get('cap_nhat', '')}")
        return 0
    item = review.get(args.ma)
    if item is None:
        print("Không có mục này trong sổ chờ duyệt.")
        return 1
    if args.cmd == "tu-choi-ten":
        review.decide(args.ma, TU_CHOI, args.nguoi, note=args.ly_do)
        print(f"Đã từ chối '{item['tu']}' → {item['ten_dich']}.")
        return 0
    kind, target, label = item["loai"], item["dich"], item["ten_dich"]
    if args.thuc_the:
        kind, target = THUC_THE, args.thuc_the
    elif args.nghia:
        kind, target, label = VIET_TAT, args.nghia.strip(), args.nghia.strip()
    if kind == THUC_THE:
        from src.runtime import build_runtime
        from src.store.base import NGUON_DUYET
        store = build_runtime().store
        entity = store.entities([target]).get(target)
        if entity is None:
            print(f"Không có thực thể {target} (hoặc đã gộp). Xem: python -m src.map tim \"<tên>\"")
            return 1
        store.add_alias(item["tu"], target, NGUON_DUYET, args.nguoi)
        label = entity.ten_chuan
    else:
        from src.text.abbrev import AbbreviationDictionary
        AbbreviationDictionary.add_approved(settings.retrieval.synonym_dict_path, item["tu"], target)
    review.decide(args.ma, DA_DUYET, args.nguoi, kind, target, label)
    print(f"Đã duyệt '{item['tu']}' → {label}. Trợ lý dùng ngay cho mọi người dùng"
          + ("." if kind == THUC_THE else "; phần mở rộng truy vấn theo từ điển có hiệu lực sau khi khởi động lại."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
