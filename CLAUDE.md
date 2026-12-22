# Hanoi Metro – Trợ lý tài liệu nội bộ (hướng dẫn cho phiên Claude)

Hệ thống RAG bằng Python để hỏi đáp, tóm tắt và soạn thảo trên kho văn bản nội bộ của Công ty Đường sắt Hà Nội
(khoảng 2.915 văn bản). LibreChat gọi vào qua một gateway tương thích OpenAI. Người dùng và tài liệu đều bằng
tiếng Việt: trả lời người dùng bằng tiếng Việt.

Thư mục này là **repo git riêng** (remote `origin` = GitHub `quanto260903/hanoi_metro`), lồng trong repo LibreChat
nhưng không thuộc repo đó. `.gitignore` loại `.env`, `data/`, `docs/`, `config/access/nguoi_dung.csv`.
Chỉ commit khi được yêu cầu, làm trên nhánh riêng, không push nếu chưa được đồng ý.
`AGENTS.md` ở thư mục cha là quy tắc của LibreChat (TypeScript), không áp dụng cho mã Python ở đây.

Tài liệu chi tiết (đọc khi cần sâu hơn file này):
- `docs/Luong_xu_ly_cau_hoi_tra_cuu*.docx`: luồng xử lý câu hỏi tra cứu (bản nguồn là Claude Doc
  https://claude.ai/artifact/3uVBtLvFy14FBwvN4nm3i5)
- `README.md`: cài đặt, ingestion, phân quyền (mục 11), enrich (12), bản đồ thực thể và hỏi lại viết tắt (13)
- `docs/Tai_lieu_thiet_ke_he_thong_Hanoi_Metro_v1.docx`: thiết kế tổng thể

## Lệnh thường dùng

```bash
# luôn dùng python của .venv (python toàn cục thiếu qdrant_client) và bật UTF-8 cho console Windows
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m pytest            # 247 test: tests/unit/<module>/ theo src/, tests/integration/
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m pytest tests/unit/map        # một module; tiện ích dùng chung ở tests/conftest.py
.venv/Scripts/python.exe -m src.gateway.server                         # gateway http://127.0.0.1:8766/v1
.venv/Scripts/python.exe -m src.map cho-duyet                          # sổ viết tắt chờ duyệt
.venv/Scripts/python.exe -m src.map duyet-ten <ma> --nguoi <email> [--thuc-the <eid> | --nghia "..."]
.venv/Scripts/python.exe -m src.map tu-choi-ten <ma> --nguoi <email>
.venv/Scripts/python.exe -m src.cli chan-doan "<câu hỏi>" --nguoi <email> [--dung <số hiệu>] [--tra-loi "..."] [--luu]
                                                                       # chẩn đoán câu trả lời không đạt (src/eval/diagnose.py, README 7.5)
```
`start_all.bat` bật Qdrant (Docker), Ollama (bge-m3) và gateway. `start_gateway.bat` tự chạy lại khi gateway dừng; `cai_tu_dong_chay.bat` đăng ký tự chạy khi đăng nhập Windows (README mục 15). Cấu hình nằm trong `.env`, mẫu ở `.env.example`,
đọc qua `src/config.py`. Đối tượng dùng chung (store, engine, entity_map, clarifier...) dựng trong `src/runtime.py`.

Lưu ý khi viết code bằng heredoc trong Bash: chuỗi `"\n"` dễ bị biến thành xuống dòng thật, gây SyntaxError.
Sửa file Python bằng công cụ Edit.

## Ba model gateway

| Model | Việc | Lệnh nhanh trong hỏi đáp |
|---|---|---|
| `hanoi-metro-hoi-dap` | hỏi đáp có trích dẫn, hiểu câu hỏi nối tiếp | `/tomtat`, `/baocao`, `/lietke` |
| `hanoi-metro-tom-tat` | tóm tắt một văn bản | |
| `hanoi-metro-soan-thao` | soạn báo cáo, tờ trình, công văn | |

Ngoài ra còn có MCP server `src/agent/mcp_server.py`. Khi bật phân quyền: `identify` chỉ tin header email
(`ACCESS_USER_HEADER`) khi kèm đúng `Authorization: Bearer <MCP_API_KEY>` (mặc định = GATEWAY_API_KEY); mọi công cụ chạy
với `Filters(access=…)` và chức năng vai trò (`TOOL_FEATURE`), ghi nhật ký `mcp:<công cụ>`; stdio → khóa. LibreChat mở
kết nối riêng từng người khi header có `{{LIBRECHAT_USER_EMAIL}}`. Thử: `tests/integration/test_mcp_access.py` (HTTP thật).

## Luồng một câu hỏi tra cứu (model `hanoi-metro-hoi-dap`)

```
LibreChat → [1] gateway, quyền → [2] hỏi lại từ lạ? ──có──→ trả câu hỏi "Cần làm rõ:" (không tìm, không gọi LLM)
                                        │ không
                                        ▼
            [3] phân tích câu hỏi → [4] bản đồ thực thể thu hẹp phạm vi → [5] tìm lai (vector + từ khóa)
            → [6] LLM viết câu trả lời có [n] → kiểm tra, khối Nguồn → stream SSE về LibreChat
```

**Bước 1 – Gateway** (`src/gateway/server.py`)
- Gateway không giữ trạng thái: lịch sử hội thoại lấy từ `messages` trong mỗi request (`parse_turns`, `history_text`).
- Xác thực bằng `GATEWAY_API_KEY`. Người hỏi nhận ra qua header `x-user-email`, và quyền ra `Filters.access`
  (`src/access/`: phòng ban, mức mật).
- `build_plan` chọn việc theo model hoặc lệnh nhanh, rồi tạo `Plan`. Mỗi câu hỏi chỉ gọi LLM một lần.
- Nhật ký truy cập ghi người hỏi, model, doc_id và kết quả. **Không ghi nội dung câu hỏi.**

**Bước 2 – Hỏi lại từ lạ** (`src/map/clarify.py`, `Clarifier.handle`)
- "Viết tắt" là chữ in hoa từ 2 ký tự trở lên (`PKT`), hoặc chữ trộn số (`XNVH2A`), dài 2–15 ký tự.
  Bỏ qua cụm có `/` như số hiệu `916/CV-VT&QLPT`.
- Một từ chỉ bị hỏi lại khi lọt qua cả 5 cửa:
  1. Danh sách bỏ qua (`CLARIFY_IGNORE`).
  2. Đã được làm rõ trong cuộc trò chuyện, hoặc đã được duyệt.
  3. Là tên gọi thực thể trong bản đồ (`EntityMap.knows`).
  4. Có trong từ điển viết tắt đã duyệt (`AbbreviationDictionary.knows`).
  5. Có trong phần kho người hỏi được xem (`store.term_in_corpus`, dùng FTS và có lọc quyền).
- Khi phải hỏi lại, câu trả về mở đầu bằng `**Cần làm rõ:**` và kèm tối đa 3 gợi ý. Gợi ý lấy từ
  `EntityMap.suggest` (difflib so dạng gộp và dạng chữ cái đầu, ngưỡng 0,6).
- Lượt sau, bộ xử lý tìm lại marker trong lịch sử và hiểu câu trả lời của người dùng: một số thứ tự, tên thực thể,
  nghĩa viết tự do, hoặc "bỏ qua". Nó viết lại câu hỏi gốc thành `"{nghĩa} ({từ})"`, rồi đi tiếp sang Bước 3.
- Nghĩa người dùng cung cấp chỉ áp dụng ngay cho cuộc trò chuyện đó. Nó được ghi vào sổ
  `data/map/ten_cho_duyet.sqlite` (bảng SQLite, giao dịch có khóa; không ghi câu hỏi) để cán bộ duyệt.
- Sau khi duyệt:
  - một thực thể được ghi vào `entity_aliases` với nguồn `duyet`;
  - một nghĩa được ghi vào `data/dictionaries/synonym_dict.json` bằng `add_approved`. Hàm này giữ kiểu xuống dòng CRLF.
- Nguyên tắc: **không đoán nghĩa của từ lạ.** Đây là lý do không dùng vector để tra từ ở bước này.
- Không hỏi lại khi: tin nhắn dài hơn `CLARIFY_MAX_WORDS` (40 từ, tức là nội dung dán vào), hoặc từ nằm trong cụm tên
  tổ chức ("Công ty SAMAN", "CÔNG TY SAMAN ABE", "ABE Co., Ltd", "Liên danh A – B"); xem `_org_name`.

**Câu xã giao và câu ngoài phạm vi**: câu chào/cảm ơn/"bạn là ai" (nhóm hữu hạn) bắt bằng quy tắc (`small_talk`, gateway).
Câu ngoài phạm vi kho (thời tiết, kiến thức chung, giải trí…) KHÔNG bắt bằng danh sách từ khóa mà bằng bộ định tuyến
theo nghĩa `src/retrieval/scope.py` (`ScopeRouter`, gọi trong `plan_ask` trước khi tìm): so vector bge-m3 câu hỏi hiện tại
(không phải câu đã ghép) với câu mẫu `config/scope/trong_pham_vi.txt` / `ngoai_pham_vi.txt` → trả `OUT_OF_SCOPE_REPLY`,
không tìm, không gọi LLM. Câu có số hiệu bỏ qua bước này; Ollama lỗi → coi là trong phạm vi. Câu nối tiếp ("ở trang bao
nhiêu") và câu sát ngưỡng (`SCOPE_UNSURE_BAND`) không tin vector mà để LLM xét kèm lịch sử (`QUERY_PLANNER=auto`,
`src/agent/planner.py`, cũng viết lại câu cho tự đủ nghĩa); LLM lỗi → câu nối tiếp được cho qua. Câu nối tiếp tìm thêm trong
các văn bản câu trước đã trích (`prior_documents`, `_prior_first`, chỉ thu hẹp Filters của người hỏi). Đo 16/12 trên 316 câu:
vector sai 21, kết hợp sai 1. Câu lọt qua: quy tắc 6 của
`ANSWER_SYSTEM` bảo LLM đáp đúng câu từ chối đó. Gặp loại câu mới lọt → thêm câu mẫu, đo lại `python -m src.eval.scope_eval`
(10/12: `SCOPE_MARGIN`=0,01 chặn nhầm 0/206 câu nội bộ, bắt 43/50 câu ngoài lề). Lượt nhận câu đáp cố định không được ghép
làm "câu hỏi trước" (`_real_turns`).

**Nhận diện ý định** (`src/agent/intent.py`, gọi trong `_dispatch` → `_routed`, chỉ model hỏi đáp, `INTENT_ROUTER`): câu
mở đầu bằng động từ tóm tắt ("tóm tắt", "nêu ý chính", vế ", tóm tắt cho tôi") → `plan_summarize`; bằng động từ soạn ("soạn",
"viết", "dự thảo"; "lập/làm/chuẩn bị" + loại văn bản; "tôi cần một tờ trình…") → `plan_report`; còn lại → tra cứu. Câu có từ
để hỏi ("ra sao", "nào", "gì"…) hoặc có chủ ngữ ("ai soạn…") không bao giờ là soạn thảo. Dùng QUY TẮC ngữ pháp, không so
vector: đo 10/12 so nghĩa cả câu chỉ đúng 47/59 ("Tìm tờ trình về chi phí AI" ra soạn thảo vì chủ đề lấn át động từ). Câu được
chuyển vẫn qua bộ định tuyến phạm vi ("viết bài thơ" → từ chối). "Tóm tắt giúp tôi"/"tóm tắt văn bản đó" → số hiệu đầu tiên
trong câu trả lời trước (`summary_ref`), không có thì hỏi lại (`ASK_WHICH_DOCUMENT`). Đo: `python -m src.eval.intent_eval
[--pham-vi]` (59/59 câu có nhãn – Claude tự viết, cần câu thật; 0/206 câu tra cứu bị chuyển nhầm). Lượt nối tiếp sau bản dự
thảo ("thêm phần kinh phí") là sửa tiếp dự thảo (xem mục soạn thảo bên dưới).

**Tóm tắt qua gateway** (`src/gateway/summary.py`, dùng cho `/tomtat`, model tóm tắt và câu nhờ tự nhiên): yêu cầu chỉ có
mô tả → tin `**Chọn văn bản cần tóm tắt:**` liệt kê tối đa `SUMMARY_PICK_CANDIDATES` văn bản (lọc quyền), người dùng trả số
thứ tự; văn bản cần hơn `SUMMARY_CONFIRM_CALLS` lượt LLM (`summary_calls`) → tin `**Văn bản dài:**` hỏi "đồng ý/không". Không
giữ trạng thái: dòng `Mã xử lý: \`tomtat s=… d=<doc_id>\`` trong tin trước; doc_id từ lịch sử luôn tra lại theo quyền.
`DocRecord.pending_pages` (frontmatter `pending_api_pages`) → ghi chú "còn N trang scan chưa đọc"; kho đã lập chỉ mục ghi
bù bằng `python -m src.cli trang-cho [--dir data/corpus_md]` (chỉ sửa metadata SQLite). **Bẫy:** `plan_summarize` văn bản
dài gọi LLM cho từng phần NGAY khi dựng plan – thử `build_plan` với văn bản dài là tốn phí thật.

**Soạn thảo theo văn bản mẫu, bản Word, sửa tiếp** (`plan_report`, `plan_revise`):
- Mẫu (`src/agent/templates.py`): `find_templates` lọc cứng loại (TTr/CV/BC), ưu tiên `huong_vb=di`, chỉ văn bản
  `pending_pages=0` và ≤ `REPORT_TEMPLATE_MAX_PAGES`, luôn mang `Filters` quyền của người hỏi; `skeleton` rút mở đầu / đề
  mục + câu đầu / kết thúc bằng code, bỏ thể thức và chữ ký, che số (`mask_numbers`). Mẫu vào `extra_doc_ids` (qua bộ chặn
  tài liệu mật) và khối "Văn bản mẫu tham khảo bố cục". `tong_hop` không dùng mẫu.
- Word (`src/agent/draft.py`, zipfile + XML, không cần python-docx): `build_docx(DraftForm, body)` theo NĐ30; gateway
  `with_word_file` bọc `plan.tail`, ghi vào `UploadStore` của người hỏi, nối liên kết `/tep/...` (chỉ khi có `FileLinks`).
  Bỏ [n], tô vàng "[cần bổ sung…]". Đã mở thử bằng Word (10/12).
- Sửa tiếp (`src/agent/revise.py`, `_revision` trong gateway): lượt trước chứa `DRAFT_NOTE` + câu mở đầu bằng động từ sửa
  (`is_revision`, không có từ để hỏi) → `parse_draft` tách đầu/nội dung/cuối/nguồn; chỉ phần nội dung gửi LLM
  (`REVISE_SYSTEM`); yêu cầu thêm nội dung (`adds_content`) mới tìm tài liệu, đánh số tiếp `last_citation + 1`; khối
  "Tài liệu bổ sung" gộp qua các lần sửa. Thử: `tests/integration/test_draft_flow.py`.

**Rẽ nhánh câu hỏi nhiệm vụ** (`src/agent/tasks.py`, `DocumentAssistant.plan_tasks`): câu "nhiệm vụ/việc được giao cho
<phòng> <tháng/năm>" không đi tìm đoạn văn mà truy vấn thẳng bảng `doc_tasks` (`SQLiteStore.tasks_query`, có lọc quyền),
trả bảng nhiệm vụ + nguồn, không gọi LLM. Tháng không kèm năm → năm gần nhất đã qua tháng đó (ghi chú cho người hỏi).
Câu hỏi "văn bản … về giao việc" (không có chữ "nhiệm vụ") vẫn đi luồng tìm văn bản. Phòng được giao do AI trích, chưa duyệt.

**Bước 3 – Phân tích câu hỏi** (`src/retrieval/query.py`, `parse_query` → `ParsedQuery`)
- Tách ra số hiệu và mã, các thuật ngữ, loại văn bản, năm, và ý định liệt kê.
- Mở rộng viết tắt theo hai chiều bằng từ điển, chỉ dùng mục đã duyệt (`src/text/abbrev.py`). Ví dụ AFC ↔
  "hệ thống thu soát vé tự động". Phần mở rộng được nối vào câu dùng để tìm, còn nội dung đã lập chỉ mục không bị sửa.

**Bước 4 – Bản đồ thực thể** (`src/map/lookup.py`, `catalog.py`, `build.py`)
- `alias_key`: bỏ dấu, chuyển chữ thường, chỉ giữ chữ và số. `AliasMatcher` tìm khớp dài nhất, không chồng nhau.
- Chỉ nhận khóa đủ đặc trưng: từ 2 từ trở lên, hoặc 1 từ dài từ 4 ký tự, hoặc dài từ 3 ký tự và có chữ số.
  Ví dụ `XN2A` → `don_vi:XN2`.
- Gợi ý vai trò lấy từ chữ đứng trước hoặc sau tên ("gửi", "của", ...). Thực thể con được tính vào.
  Nhiều thực thể thì lấy giao các tập văn bản.
- Ra một tập `doc_ids` làm **phạm vi ưu tiên**. Tập lớn hơn `ENTITY_MAP_MAX_DOCS` (1500) bị coi là quá rộng và bỏ qua.
- Đơn vị vận hành kéo theo tuyến của nó (`tuyen_cua_don_vi` trong `config/map/thuc_the.yaml`, `EntityMap.related`):
  "Xí nghiệp 2A" gồm cả văn bản về tuyến 2A, ga và depot tuyến 2A. Chỉ áp dụng khi câu không gợi ý vai trò ("gửi XN2A").
- Danh mục tên gọi nằm trong `config/map/` và bảng `entity_aliases` (SQLite), nạp lại mỗi 5 phút.

**Bước 5 – Tìm lai** (`src/retrieval/engine.py`, `SearchEngine.search`)
- Kết quả tìm trong phạm vi bản đồ và kết quả tìm toàn kho được **xen kẽ 1–1** (`MAP_INTERLEAVE=on`), vì bản đồ thiếu văn bản
  đúng ở khoảng 1/3 số câu có tên thực thể. `off` = chia chỗ cũ: phạm vi lấy k − `MAP_GLOBAL_SLOTS` đoạn, toàn kho bù cho đủ k.
- Nhánh vector thưa là BM25 theo từ; IDF do Qdrant tính lúc truy vấn (`python -m src.cli idf [bat|tat]`, có hiệu lực ngay).
  Đo 16/12 trên 504 câu (xen kẽ + IDF): R@5 351 → 366, đoạn có đáp án nằm trong phần gửi LLM 369 → 379; mất 3 câu tự sinh
  kiểu "Văn bản của <cơ quan> về <chủ đề chung>". Chỉ bật IDF, không xen kẽ: gần như không đổi.
- Câu nêu kỳ ("tháng 8/2026", "quý III", "01–20/3/2026", `src/text/period.py`) → xen kẽ kết quả trong văn bản CỦA đúng kỳ đó
  (`PERIOD_PREFER=on`, trường `ky_van_ban` trong `doc_fields`; tiền tố `kh:` = kỳ nằm ở phần kế hoạch). Đo 17/12: 17 câu hỏi
  báo cáo theo kỳ, đúng văn bản ở vị trí 1: 3 → 14, trong 3 vị trí đầu: 7 → 17; 638 câu khác không đổi đáng kể. Sau khi nạp hoặc
  đọc bù văn bản PHẢI chạy `python -m src.indexing.enrich bo-sung` (không gọi API): tính lại kỳ và tỷ lệ đọc được; bỏ bước này
  thì cảnh báo "đọc kém" sai (17/12: 817 văn bản, thật ra chỉ 4).
- `bo-sung` còn sửa số hiệu, ngày, loại (`src/indexing/metadata.py`, cần `data/corpus_md` và PDF gốc; `--thu` chỉ đếm): số và
  ngày đóng thành dòng rời, ngày ký số, tên file. Chữ gõ máy thắng tên file, chữ viết tay trên trang scan thì tên file thắng
  (đã xem ảnh 28 văn bản, 17/12). Giá trị đã mở bản gốc xác nhận ghi vào `config/metadata/sua_tay.csv`, thắng mọi quy tắc. Dấu vết
  cũ → mới ở trường `sua_metadata`. Chạy lại `src.cli index` làm mất các sửa đổi này → phải chạy `bo-sung` sau đó. Chép sang
  Qdrant mất ~10 phút; đứt giữa chừng thì chạy lại. Loại mới: TLKT (tài liệu kỹ thuật), QTr, STAY, TCh, PL – thêm loại thì
  thêm vào `KNOWN_TYPES` (`query.py`), không thì bị liệt kê như công văn.
- Câu không nêu thời gian (`ParsedQuery.timed` sai) → hiểu là hỏi hiện tại (`src/retrieval/recency.py`): trong kết quả cùng loại,
  cùng chủ đề (trích yếu chung ≥75% từ) bản mới đứng trước (`RECENCY_PREFER=on`); ngữ cảnh có dòng "Ban hành:" và quy tắc 5 của
  `ANSWER_SYSTEM`; nguồn được trích từ `OLD_SOURCE_YEARS` (2) năm trở lên thì kèm ghi chú "Nguồn đã cũ". Hạ bậc mọi văn bản cũ:
  đã thử, không hơn. Đo bằng `data/eval/xep_hang/cu_moi.py` + `v7.py`. Văn bản chưa có ngày (39%) không được xét.
- Câu liệt kê (`SearchEngine.listing`): chỉ khi từ liệt kê đi với loại văn bản ("liệt kê các nhà ga" → LLM). Lọc cứng loại, kỳ,
  đơn vị ("của X" = X ban hành/chủ trì); chủ đề so với số hiệu, trích yếu, tên file rồi mới tới phần đầu nội dung. Luôn kèm
  ghi chú điều kiện đã áp dụng và số văn bản thiếu loại/ngày. Công văn gồm cả mã cơ quan trong `loai_vb` (SXD, VP…).
- Khi có phạm vi bản đồ, mỗi lượt chạy **hai câu tìm** rồi xen kẽ kết quả (`_both`): cả câu, và phần chủ đề đã bỏ
  tên thực thể (`strip_phrases`). Chỉ dùng phần chủ đề thì mất tín hiệu "văn bản CỦA đơn vị" (đo: R@10 câu có tên
  đơn vị 77% → 70%); chỉ dùng cả câu thì tên đơn vị lấn át chủ đề ("hạ tầng truyền dẫn của XN2A" ra thông báo chung).
- Hai nhánh tìm (nhánh từ khóa chỉ chạy khi câu có số hiệu/mã, `KEYWORD_BRANCH=codes`; đo 04/12: R@10 69→72–73%, p95 1,3 s → 0,3 s):
  - Nhánh vector: Qdrant, bge-m3 dense 1024 chiều kèm sparse.
  - Nhánh từ khóa (`KEYWORD_BACKEND=sqlite`): khớp mã chính xác, rồi FTS BM25 (tiêu đề hệ số 3),
    rồi số hiệu gần đúng (từ 0,8).
- Gộp kết quả bằng RRF (`RRF_K`=60). Sau đó:
  - xếp theo tầng mã;
  - chèn văn bản có bằng chứng về đơn vị sở hữu;
  - giữ tối đa 3 đoạn cho mỗi văn bản;
  - với cặp bản Việt/Anh thì ưu tiên bản tiếng Việt.
- Mở rộng đoạn cha cho 16 kết quả đầu (`SEARCH_PARENT_EXPAND`). Reranker tắt (`RERANK=off`): đo 04/12 trên CPU tăng R@10 câu tự nhiên 38→45% nhưng ~30 s/câu. Cộng điểm thay chia chỗ 7+1: chỉ hơn 1/180 câu, không đổi.
- Mọi truy vấn đều mang `Filters` quyền và mức mật; không bao giờ bỏ qua bộ lọc quyền. Năm, loại văn bản được hỏi (`loai_hoi`:
  "Báo cáo nào…", "Tìm quyết định…") và hướng đến/đi trong câu là **ưu tiên**, không lọc cứng (`_preferred`): xen kẽ kết quả
  khớp với không lọc, vì 30–43% văn bản chưa có các trường này.
- Câu hỏi quan hệ có số hiệu ("văn bản nào thay thế X", "căn cứ của X", "X còn hiệu lực không") → `src/agent/relations.py`,
  `plan_relations`: bảng `doc_relations` hai chiều, lọc quyền, không gọi LLM.

**Bước 6 – Viết câu trả lời** (`src/agent/assistant.py`, `prompts.py`, `llm.py`)
- `build_context` đánh số [n] theo từng văn bản, ngân sách 15.000 token (`AGENT_CONTEXT_BUDGET_TOKENS`), lấy 16 đoạn
  (`SEARCH_FINAL_K`, `SEARCH_PARENT_EXPAND`). Đo 17/12 trên 364 câu: đáp án nằm trong ngữ cảnh 234 (6.000/8 đoạn) → 251.
- Đầu ra `LLM_MAX_TOKENS` 10.000 gồm cả token suy luận; chạm trần thì câu trả lời kèm `CUT_NOTE`. Chỉ bước viết câu trả lời
  suy luận (`LLM_ANSWER_REASONING_EFFORT=medium`); bước phụ và lượt gọi công cụ giữ `LLM_REASONING_EFFORT=none` (OpenAI trả 400).
- Prompt `ANSWER_SYSTEM`: chỉ trả lời từ ngữ cảnh, trích dẫn [n], nói rõ khi không có thông tin.
- Khi LLM là dịch vụ ngoài, bộ chặn danh sách đen (`Blocklist.assert_allowed`) chạy trước khi gửi.
- Sau khi có câu trả lời:
  - `cited_sources` chỉ giữ những nguồn được trích;
  - liên kết mở tài liệu gốc được ký, sống 24 giờ;
  - `unsupported_facts` cảnh báo số liệu không có trong ngữ cảnh;
  - ghi chú được nối vào cuối.
- Gateway stream SSE. Với plan trả thẳng (`Plan.direct`), ghi chú được nối bằng `_with_notes`.

## Tin nhắn có file đính kèm (`src/files/`, README mục 14)

LibreChat (`fileConfig` trong `librechat.yaml`, bắt buộc có `defaultLLMDeliveryPath.fallback: provider`, nếu không XLSX bị trích thành chữ) gửi file dạng phần nội dung
`{"type":"file","file":{"filename","file_data":"data:<mime>;base64,..."}}`. Trong `chat()`, `parse_messages` tách phần chữ
và phần file. `file_reply` chạy **trước** `build_plan`. Nếu nó trả `None`, câu hỏi đi theo luồng 6 bước như thường.

- **1 PDF/DOCX** → `ReviewFlow` (`src/files/review.py`), gọi LLM nhiều lượt:
  1. rút dàn ý dạng JSON;
  2. tra chính xác các số hiệu được viện dẫn;
  3. với mỗi mục: `engine.search` rồi LLM đối chiếu;
  4. LLM viết ý kiến tổng hợp.

  `SourceRegistry` đánh số [n] chung cho cả câu trả lời. File mật (dấu "MẬT", thẻ `#mat`, md5 trong danh sách chặn)
  không được gửi tới LLM bên ngoài.
- **2 XLSX** → `ExcelFlow` (`excel_flow.py`, lõi trong `excel.py`): ghép cột qua 4 tầng, rồi trả bảng xác nhận.
  - Tin xác nhận mở đầu bằng `**Xác nhận ghép cột:**` và có dòng `Mã xử lý: \`d=<fid> m=<fid> | <plan code>\``.
    Lượt sau dựng lại cách ghép từ dòng đó, vì gateway không giữ trạng thái.
  - Code ghi file. LLM chỉ đề xuất ghép cột ở tầng 4, không bao giờ chép dữ liệu.
- File tạm nằm trong `UploadStore` (`UPLOAD_DIR`, thư mục theo `principal.user_key`). Liên kết tải về là
  `/tep/<fid>/<tên>`, ký bằng `FileLinks` theo người dùng và hạn dùng.
- PDF scan: `src/files/scan.py` (`UPLOAD_OCR=vlm`). Soát dấu mật bằng RapidOCR trên máy TRƯỚC khi gửi ảnh ra VLM đám mây.
- Mọi lần gửi nội dung ra LLM đều đi qua `assistant._check_outbound`, truyền vào cả md5 của file gửi lên.

**Tạo file Word / Excel / PDF trong khung chat** (bản test Minh Test, 21/12): công cụ agent `tao_file` (`src/agent/tools.py`) –
LLM viết nội dung Markdown, `src/files/xuat_file.py` dựng file (Word zipfile + XML qua `draft.package_docx`, Excel openpyxl, PDF
PyMuPDF + font `config/fonts/DejaVuSans*`). Gateway gắn `assistant.file_sink` cho từng yêu cầu (lưu vào `UploadStore` của người hỏi,
liên kết `/tep/...` ký theo người đó); không có `FileLinks` thì agent không có công cụ này. Câu xin file (`intent.file_request`) →
`_wants_file` → agent, kèm toàn bộ câu trả lời trước (`previous_answer`). Liên kết do `AgentRun.finish` gắn (khối "Tệp tải về",
`loop.files_block`): tải về + "Xem trước" (tab mới; `&xem=1` → inline cho .pdf/.png/.html) + ảnh PNG đầu trang 1 hiện trong câu trả lời.
Không dùng khối artifact của LibreChat: khung xem Sandpack cần bundler trên Internet → đen, TIME_OUT.

**Nút "Web Search"** (bản test, 21/12): header `X-Tim-Web: 1` (LibreChat bản test gửi khi người dùng bật nút trong khung chat)
→ gateway gắn `assistant.force_web` trên bản sao của yêu cầu → `_forced_web` đưa câu hỏi đáp vào agent (trừ lệnh nhanh, tin chọn
văn bản, sửa dự thảo, nhờ tóm tắt) → `AgentRun(force_web=True)`: thêm `prompts.AGENT_FORCE_WEB`, chưa gọi `web_search` thì nhắc
một lần (`AGENT_MUST_WEB`). Đọc web vẫn 3 bậc như thường; agent tự quyết có tìm thêm kho không.

**Tìm kỹ trên web chỉ cho câu thuộc lĩnh vực công ty** (21/12): `intent.work_related` (danh mục cụm từ
`config/scope/linh_vuc_cong_ty.txt`, đọc lại khi file đổi; hoặc câu có mã tiêu chuẩn) xét câu hỏi + các câu "Người dùng:" trong
lịch sử. Không thuộc lĩnh vực và người hỏi không bảo tìm kỹ (`loop._RX_DEEP`) → `Toolbox.deep_allowed=False`: `web_search` hạ
`muc_do="ky"` về tìm thường, kèm ghi chú cho AI. Không dùng `ScopeRouter` cho việc này (nó xếp luật quân sự vào trong phạm vi).
Test: `tests/unit/files/test_xuat_file.py`.

## Bất biến và bẫy

- Không bao giờ để bước nào làm mất quyền: `term_in_corpus`, tìm kiếm, liệt kê và liên kết mở file đều lọc theo
  `Filters.access`. Trong `_filter_sql`, mệnh đề `EXISTS` trên `doc_access` phải ghi rõ cột ngoài (`d.doc_id`).
  Ghi trơn `doc_id` thì điều kiện luôn đúng, dẫn tới lộ văn bản.
- Không ghi nội dung câu hỏi vào nhật ký hay sổ duyệt.
- Từ điển chỉ dùng mục `approved: true`. Nghĩa mới cần khởi động lại gateway mới vào bước mở rộng;
  thực thể mới có hiệu lực ngay qua cache mtime.
- Test dùng dữ liệu giả. Tên chuẩn của thực thể lấy từ store (ví dụ `_xn2(store)` trong `tests/integration/test_clarify.py`), không viết cứng.
- Tra viết tắt dùng khóa chính xác (bộ nhớ hoặc SQL), không dùng vector. Vector chỉ dùng ở Bước 5, khi đã biết nghĩa.
- Giữ SQLite (sau này PostgreSQL, `src/store/postgres.py`). `src/store/mongo_map.py` chỉ để benchmark,
  không phải hướng chính.

## Kho văn bản và tình trạng bóc tách (đo 02/12/2026)

- Kho gốc `D:\40GB`: 23.363 PDF, 274 .docx, 93 .xlsx. Chỉ mục có 3.101 văn bản: 2.915 PDF + 186 Word/Excel.
- Word/Excel: `python -m src.ingestion.office chay` (src/ingestion/office.py) chuyển sang Markdown cùng định dạng PDF
  (thư mục văn thư và "Nguồn cho AI", trừ thư mục thử nghiệm và thư mục cá nhân), rồi `src.cli index --dir data/corpus_md`,
  `src.indexing.enrich chay [--ai] --doc-file …`, `src.map dung`. Bản .doc/.xls cũ và 7 file hỏng chưa đọc được.
- **1.126/2.915 PDF trong chỉ mục ở trạng thái `partial`**: chỉ có trang có sẵn chữ, ~22.800 trang scan chưa gửi VLM
  (ví dụ phụ lục tài sản tuyến 2A mất trang tiêu đề và mục "Hệ thống truyền dẫn"). Đọc bù: `src.ingestion.corpus`
  (batch-submit/collect rồi assemble, index) – tốn phí VLM, cần người quyết định.
- 18.796 PDF chỉ là ảnh scan chưa từng OCR (phần lớn có thể là bản trùng) – chưa vào chỉ mục.

## Giới hạn đã biết

- Hỏi lại từ lạ áp dụng cho mọi chức năng của gateway (hỏi đáp, `/lietke`, tóm tắt, soạn thảo: chạy trước khi tách
  lệnh) và cho MCP (trả "Cần làm rõ" để agent hỏi người dùng; tra kho trong phạm vi người gọi). Chỉ với store SQLite.
- Viết tắt tiếng Anh in hoa không có trong phần kho người hỏi được xem vẫn bị hỏi lại, trừ ~80 từ phổ thông một nghĩa
  trong `CLARIFY_IGNORE_DEFAULT` (src/config.py). Viết tắt đường sắt nhiều nghĩa (PSD, ATS…) cố ý không bỏ qua.
- Cơ quan tự gom còn tên trùng và chức danh/người bị bóc nhầm (03/12: 153 gợi ý gộp, 308 gợi ý loại). Rà soát:
  `python -m src.map goi-y-gop` → cán bộ điền cột Quyết định → `ap-dung-gop` (src/map/review.py). Gộp lưu nguồn
  "duyet"; tên đã loại vào `config/map/khong_phai_co_quan.txt` để lần dựng lại không gom lại.
- File đính kèm:
  - đã thử trên LibreChat thật (máy chủ, 04/12) với 2 XLSX: bảng xác nhận đúng, lượt "đồng ý" ra file, tải được.
    LibreChat **không gửi lại** file của tin nhắn cũ: lượt sau chỉ có chữ, file lấy từ `UploadStore`.
    Luồng 1 PDF/DOCX (`ReviewFlow`) chưa thử trên giao diện thật;
  - chưa có bộ dữ liệu thật để đo (bước 4 của lộ trình trong tài liệu thiết kế).

## Góp ý của người dùng thử (17/12/2026)

- Dưới câu trả lời mới nhất, LibreChat hỏi "có đúng ý bạn không?", chưa đúng thì hỏi câu trả lời mong muốn (≤1000 ký tự). Lưu vào
  trường `feedback` có sẵn của tin nhắn trong MongoDB. Bật/tắt và sửa chữ: `interface.feedbackPrompt` trong `librechat.yaml`.
- Cần ảnh LibreChat tự dựng `hanoi-metro-librechat:gop-y`: mã ở nhánh `gop-y-thu-nghiem` của repo LibreChat (worktree
  `D:\LibreChat\gop-y`, từ 4700c44eb = bản máy chủ), `D:\LibreChat\gop-y-anh\Dockerfile` chép 3 thư mục dist lên ảnh gốc. Cài gói
  bằng `npx npm@11.13.0 ci`. Nâng LibreChat thì phải dựng lại ảnh này; ảnh gốc gặp `feedbackPrompt` chỉ bỏ qua, không hỏi nữa.
- Xuất CSV: `python -m src.eval.feedback_export [--tu YYYY-MM-DD] [--kem-nguoi]` → `data/gop_y/`. Chỉ đọc tin nhắn đã được góp ý.

## Đo thử (`src/eval/`, kết quả trong `data/eval/` và mục "Kết quả đo thử" của tài liệu thiết kế)

```bash
# cần Qdrant (Docker: hanoi_metro_qdrant) + Ollama bge-m3; hai lệnh có LLM tốn lượt gọi API
.venv/Scripts/python.exe -m src.eval.gen_questions --n 60      # 180 câu TỰ SINH từ metadata (gọi LLM)
.venv/Scripts/python.exe -m src.eval.excel_eval                # 15 ca Excel, 3 cấu hình ghép cột (gọi LLM)
.venv/Scripts/python.exe -m src.eval.review_eval --n 6         # phân tích văn bản, LLM giám khảo (~200 lượt LLM)
```
Đo tìm kiếm: `run_bakeoff(rt.engine, load_questions(...), MAP_CONFIGS)` trong `src/eval/bakeoff.py`.
Kết quả lần 1 (01/12/2026):
- Lai và vector ngang nhau. Câu diễn đạt khác chữ mới đạt khoảng 40% R@5.
- Chỉnh `RRF_WEIGHTS` chỉ thay đổi trong sai số, nên mặc định vẫn để trống.
- Excel ghép đúng 97% số cột, không có lỗi im lặng.
- Câu hỏi đo là câu tự sinh. Phải có bộ câu hỏi thật trước khi đổi cấu hình tìm kiếm.
