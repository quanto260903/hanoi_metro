"""
Hanoi Metro AI Agent - Bản đồ thực thể trên MongoDB (bản thử để so sánh với SQLite, chưa dùng khi chạy thật).

Thiết kế theo lối "tài liệu" quen dùng của MongoDB, không chép nguyên bảng SQL sang:
  entities  {_id: entity_id, loai, ten_chuan, ten_fold, ma, cha_id, con_hieu_luc,
             aliases: [{fold, alias, nguon, nguoi_duyet}]}
  documents {_id: doc_id, muc_mat, nam, loai_vb, huong, muc_nhay_cam, trang_thai_hieu_luc,
             phong: [nhãn phòng], thuc_the: [{e, r, chi_tiet, trang, nguon, do_tin_cay, pb, nguoi_duyet}]}
Cạnh văn bản — thực thể nhúng trong văn bản (đọc một văn bản ra đủ bản đồ của nó), cách viết khác nhúng trong
thực thể. Giao diện các hàm giống SQLiteStore để EntityMap / build_map dùng được cả hai.

Lưu ý: MongoDB chạy đơn (không replica set) không có giao dịch nhiều bản ghi — một lần gộp thực thể là nhiều
lần ghi riêng lẻ; nếu dừng giữa chừng, bản đồ ở trạng thái dở dang (bộ so sánh src.map.bench đo việc này).
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.store.base import NGUON_DUYET, NGUON_LUAT, DocEntity, Entity, alias_key, nguon_rank

_DOC_MAP_COLUMNS = ("huong", "muc_nhay_cam", "trang_thai_hieu_luc")
_EDGE_KEYS = (("chi_tiet", "chi_tiet"), ("do_tin_cay", "do_tin_cay"), ("phien_ban_bo_trich", "pb"),
              ("nguoi_duyet", "nguoi_duyet"))


class FaultInjected(RuntimeError):
    """Lỗi giả lập (bộ so sánh dùng để thử dừng giữa chừng)."""


def _edge_doc(e: DocEntity, nguon: str) -> dict:
    d = {"e": e.entity_id, "r": e.vai_tro, "nguon": nguon, "trang": e.trang}
    for attr, key in _EDGE_KEYS:
        if getattr(e, attr):
            d[key] = getattr(e, attr)
    return d


def _put_alias(aliases: List[dict], alias: str, nguon: str, nguoi_duyet: str) -> None:
    key = alias_key(alias)
    if not key:
        return
    for a in aliases:
        if a["fold"] == key:
            if nguon_rank(a["nguon"]) > nguon_rank(nguon):
                return
            a.update(alias=alias, nguon=nguon, nguoi_duyet=nguoi_duyet or None)
            return
    aliases.append({"fold": key, "alias": alias, "nguon": nguon, "nguoi_duyet": nguoi_duyet or None})


class MongoMapStore:
    def __init__(self, uri: str = "mongodb://127.0.0.1:27017", db: str = "hm_ban_do", client=None):
        from pymongo import MongoClient
        self.client = client or MongoClient(uri, serverSelectionTimeoutMS=5000)
        self.db = self.client[db]
        self.ents = self.db["entities"]
        self.docs = self.db["documents"]
        self.fault_step: Optional[str] = None      # bộ so sánh đặt tên bước để giả lập dừng giữa chừng
        self.ensure_indexes()

    def ensure_indexes(self) -> None:
        self.ents.create_index("aliases.fold")
        self.ents.create_index("cha_id")
        self.ents.create_index([("loai", 1), ("ten_fold", 1)])
        self.ents.create_index("ten_fold")
        self.docs.create_index([("thuc_the.e", 1), ("thuc_the.r", 1)])
        self.docs.create_index("phong")

    def drop(self) -> None:
        self.client.drop_database(self.db.name)

    def _step(self, name: str) -> None:
        if self.fault_step == name:
            raise FaultInjected(name)

    # ------------------------------------------------------------------ nạp hàng loạt (chép từ SQLite / dữ liệu giả)
    def load(self, docs: Iterable[Tuple[dict, Sequence[str], Sequence[DocEntity]]],
             entities: Iterable[Tuple[Entity, Sequence[Tuple[str, str, str, str]]]], batch: int = 5000) -> None:
        """docs: (cột văn bản, nhãn phòng, cạnh); entities: (thực thể, [(alias_fold, alias, nguon, nguoi_duyet)])."""
        from pymongo import InsertOne
        buf = []
        for e, aliases in entities:
            buf.append(InsertOne({"_id": e.entity_id, "loai": e.loai, "ten_chuan": e.ten_chuan,
                                  "ten_fold": alias_key(e.ten_chuan), "ma": e.ma or None, "cha_id": e.cha_id or None,
                                  "con_hieu_luc": bool(e.con_hieu_luc),
                                  "aliases": [{"fold": f, "alias": a, "nguon": n, "nguoi_duyet": p or None}
                                              for f, a, n, p in aliases]}))
            if len(buf) >= batch:
                self.ents.bulk_write(buf, ordered=False)
                buf = []
        if buf:
            self.ents.bulk_write(buf, ordered=False)
        buf = []
        for row, phong, edges in docs:
            d = {"_id": row["doc_id"], **{k: v for k, v in row.items() if k != "doc_id" and v is not None},
                 "phong": list(dict.fromkeys(phong)), "thuc_the": [_edge_doc(e, e.nguon) for e in edges]}
            buf.append(InsertOne(d))
            if len(buf) >= batch:
                self.docs.bulk_write(buf, ordered=False)
                buf = []
        if buf:
            self.docs.bulk_write(buf, ordered=False)

    # ------------------------------------------------------------------ nhãn phân quyền
    def set_access_labels(self, doc_id: str, phong: Sequence[str], nguon: str = "", ghi_chu: str = "") -> None:
        self.docs.update_one({"_id": doc_id}, {"$set": {"phong": list(dict.fromkeys(phong))}}, upsert=True)

    def access_labels(self, doc_ids: Sequence[str]) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {d: [] for d in doc_ids}
        for d in self.docs.find({"_id": {"$in": list(doc_ids)}}, {"phong": 1}):
            out[d["_id"]] = list(d.get("phong", []))
        return out

    # ------------------------------------------------------------------ thực thể
    def upsert_entities(self, entities: Sequence[Entity], nguon: str = NGUON_LUAT) -> int:
        from pymongo import ReplaceOne
        old = {d["_id"]: d for d in self.ents.find({"_id": {"$in": [e.entity_id for e in entities]}})}
        ops = []
        for e in entities:
            prev = old.get(e.entity_id)
            aliases = list(prev["aliases"]) if prev else []
            for alias in dict.fromkeys([e.ten_chuan, *e.aliases]):
                _put_alias(aliases, alias, nguon, "")
            ops.append(ReplaceOne({"_id": e.entity_id}, {
                "loai": e.loai, "ten_chuan": e.ten_chuan, "ten_fold": alias_key(e.ten_chuan), "ma": e.ma or None,
                "cha_id": e.cha_id or None,
                "con_hieu_luc": bool(e.con_hieu_luc) if prev is None else prev["con_hieu_luc"],
                "aliases": aliases}, upsert=True))
        if ops:
            self.ents.bulk_write(ops, ordered=False)
        return len(entities)

    def add_alias(self, alias: str, entity_id: str, nguon: str, nguoi_duyet: str = "") -> None:
        doc = self.ents.find_one({"_id": entity_id}, {"aliases": 1})
        if doc is None:
            return
        aliases = doc["aliases"]
        _put_alias(aliases, alias, nguon, nguoi_duyet)
        self.ents.update_one({"_id": entity_id}, {"$set": {"aliases": aliases}})

    def merge_entities(self, src_id: str, dst_id: str, nguoi_duyet: str) -> int:
        """Như SQLiteStore.merge_entities. Trả số bản ghi đã phải ghi (đo chi phí sửa)."""
        from pymongo import UpdateOne
        writes = 0
        src = self.ents.find_one({"_id": src_id}, {"aliases": 1}) or {"aliases": []}
        dst = self.ents.find_one({"_id": dst_id}, {"aliases": 1})
        if dst is not None:
            aliases = dst["aliases"]
            for a in src["aliases"]:
                _put_alias(aliases, a["alias"], NGUON_DUYET, nguoi_duyet)
            self.ents.update_one({"_id": dst_id}, {"$set": {"aliases": aliases}})
            writes += 1
        self.ents.update_one({"_id": src_id}, {"$set": {"aliases": []}})
        writes += 1
        self._step("canh")
        ops = []
        for d in self.docs.find({"thuc_the.e": src_id}, {"thuc_the": 1}):
            have = {(t["e"], t["r"]) for t in d["thuc_the"]}
            new = []
            for t in d["thuc_the"]:
                if t["e"] == src_id:
                    if (dst_id, t["r"]) in have:
                        continue
                    t = {**t, "e": dst_id}
                    have.add((dst_id, t["r"]))
                new.append(t)
            ops.append(UpdateOne({"_id": d["_id"]}, {"$set": {"thuc_the": new}}))
        half = len(ops) // 2
        if ops[:half]:
            self.docs.bulk_write(ops[:half], ordered=False)
        self._step("giua_canh")
        if ops[half:]:
            self.docs.bulk_write(ops[half:], ordered=False)
        writes += len(ops)
        writes += self.ents.update_many({"cha_id": src_id}, {"$set": {"cha_id": dst_id}}).modified_count
        self._step("ngung_hieu_luc")
        self.ents.update_one({"_id": src_id}, {"$set": {"con_hieu_luc": False}})
        return writes + 1

    @staticmethod
    def _to_entity(d: dict) -> Entity:
        return Entity(d["_id"], d["loai"], d["ten_chuan"], d.get("ma") or "", d.get("cha_id") or "",
                      bool(d.get("con_hieu_luc", True)))

    def entities(self, entity_ids: Optional[Sequence[str]] = None, loai: Optional[Sequence[str]] = None,
                 active_only: bool = True) -> Dict[str, Entity]:
        q: dict = {}
        if active_only:
            q["con_hieu_luc"] = True
        if loai:
            q["loai"] = {"$in": list(loai)}
        if entity_ids is not None:
            q["_id"] = {"$in": list(entity_ids)}
        return {d["_id"]: self._to_entity(d) for d in self.ents.find(q, {"aliases": 0})}

    def entity_aliases(self, nguon: Optional[str] = None) -> List[Tuple[str, str]]:
        pipe: list = [{"$match": {"con_hieu_luc": True}}, {"$unwind": "$aliases"}]
        if nguon:
            pipe.append({"$match": {"aliases.nguon": nguon}})
        pipe.append({"$project": {"_id": 1, "f": "$aliases.fold"}})
        return [(d["f"], d["_id"]) for d in self.ents.aggregate(pipe)]

    def find_entities(self, name: str) -> List[str]:
        key = alias_key(name)
        return [d["_id"] for d in self.ents.find({"con_hieu_luc": True, "$or": [{"aliases.fold": key}, {"ten_fold": key}]},
                                                 {"_id": 1})]

    # ------------------------------------------------------------------ cạnh văn bản — thực thể
    def set_doc_entities(self, doc_id: str, edges: Sequence[DocEntity], nguon: str) -> None:
        d = self.docs.find_one({"_id": doc_id}, {"thuc_the": 1}) or {}
        keep = [t for t in d.get("thuc_the", []) if t["nguon"] != nguon]
        rank = {(t["e"], t["r"]): nguon_rank(t["nguon"]) for t in keep}
        for e in edges:
            k = (e.entity_id, e.vai_tro)
            if k in rank and rank[k] >= nguon_rank(nguon):
                continue
            keep = [t for t in keep if (t["e"], t["r"]) != k]
            keep.append(_edge_doc(e, nguon))
            rank[k] = nguon_rank(nguon)
        self.docs.update_one({"_id": doc_id}, {"$set": {"thuc_the": keep}}, upsert=True)

    def doc_entities(self, doc_ids: Sequence[str]) -> List[DocEntity]:
        out: List[DocEntity] = []
        for d in self.docs.find({"_id": {"$in": list(doc_ids)}}, {"thuc_the": 1}):
            for t in d.get("thuc_the", []):
                out.append(DocEntity(t["e"], t["r"], t.get("chi_tiet") or "", t.get("trang"), t["nguon"],
                                     t.get("do_tin_cay") or "", t.get("pb") or "", t.get("nguoi_duyet") or "", d["_id"]))
        out.sort(key=lambda x: (x.doc_id, x.vai_tro, x.entity_id))
        return out

    def expand(self, entity_ids: Sequence[str]) -> List[str]:
        """Thực thể + mọi thực thể con còn hiệu lực (tối đa 5 tầng), dùng $graphLookup."""
        ids = list(entity_ids)
        pipe = [{"$match": {"_id": {"$in": ids}}},
                {"$graphLookup": {"from": "entities", "startWith": "$_id", "connectFromField": "_id",
                                  "connectToField": "cha_id", "as": "con", "maxDepth": 4,
                                  "restrictSearchWithMatch": {"con_hieu_luc": True}}},
                {"$project": {"con._id": 1}}]
        out = dict.fromkeys(ids)
        for d in self.ents.aggregate(pipe):
            out.update(dict.fromkeys(c["_id"] for c in d["con"]))
        return list(out)

    def docs_for_entities(self, entity_ids: Sequence[str], vai_tro: Optional[Sequence[str]] = None,
                          descendants: bool = True, phong: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
        if not entity_ids:
            return {}
        ids = self.expand(entity_ids) if descendants else list(entity_ids)
        cond: dict = {"e": {"$in": ids}}
        if vai_tro:
            cond["r"] = {"$in": list(vai_tro)}
        q: dict = {"thuc_the": {"$elemMatch": cond}}
        if phong is not None:
            q["phong"] = {"$in": list(phong)}
        idset, roles_ok = set(ids), set(vai_tro or ())
        out: Dict[str, List[str]] = {}
        for d in self.docs.find(q, {"thuc_the.e": 1, "thuc_the.r": 1}):
            roles = out.setdefault(d["_id"], [])
            for t in d["thuc_the"]:
                if t["e"] in idset and (not roles_ok or t["r"] in roles_ok) and t["r"] not in roles:
                    roles.append(t["r"])
        return out

    def entity_doc_counts(self, entity_id: str) -> Dict[str, int]:
        pipe = [{"$match": {"thuc_the.e": entity_id}}, {"$unwind": "$thuc_the"},
                {"$match": {"thuc_the.e": entity_id}}, {"$group": {"_id": "$thuc_the.r", "n": {"$sum": 1}}},
                {"$sort": {"n": -1}}]
        return {d["_id"]: d["n"] for d in self.docs.aggregate(pipe)}

    def set_doc_map_columns(self, rows: Sequence[Tuple[str, str, str, str]]) -> None:
        from pymongo import UpdateOne
        ops = [UpdateOne({"_id": d}, {"$set": {"huong": h or None, "muc_nhay_cam": m or None,
                                               "trang_thai_hieu_luc": t or None}}) for d, h, m, t in rows]
        if ops:
            self.docs.bulk_write(ops, ordered=False)

    def doc_map_columns(self, doc_ids: Sequence[str]) -> Dict[str, Dict[str, str]]:
        return {d["_id"]: {k: d.get(k) or "" for k in _DOC_MAP_COLUMNS}
                for d in self.docs.find({"_id": {"$in": list(doc_ids)}}, {k: 1 for k in _DOC_MAP_COLUMNS})}

    def prune_entities(self) -> int:
        used = {d["_id"] for d in self.docs.aggregate([{"$unwind": "$thuc_the"}, {"$group": {"_id": "$thuc_the.e"}}],
                                                      allowDiskUse=True)}
        dead = [d["_id"] for d in self.ents.find({"_id": {"$regex": ":auto-"}, "aliases.nguon": {"$ne": NGUON_DUYET}},
                                                 {"_id": 1}) if d["_id"] not in used]
        if dead:
            self.ents.delete_many({"_id": {"$in": dead}})
        return len(dead)

    def map_stats(self) -> Dict[str, Dict[str, int]]:
        ent = {d["_id"]: d["n"] for d in self.ents.aggregate([{"$match": {"con_hieu_luc": True}},
                                                               {"$group": {"_id": "$loai", "n": {"$sum": 1}}}])}
        edges = {d["_id"]: d["n"] for d in self.docs.aggregate([{"$unwind": "$thuc_the"},
                                                                 {"$group": {"_id": "$thuc_the.r", "n": {"$sum": 1}}}])}
        docs = self.docs.count_documents({"thuc_the.0": {"$exists": True}})
        return {"thuc_the": ent, "canh": edges, "van_ban": {"co_canh": docs}}

    def storage_bytes(self) -> Dict[str, int]:
        self.client.admin.command("fsync")          # ghi điểm kiểm tra để số dung lượng đúng ngay sau khi nạp
        s = self.db.command("dbStats")
        return {"du_lieu": int(s.get("storageSize", 0)), "chi_muc": int(s.get("indexSize", 0))}
