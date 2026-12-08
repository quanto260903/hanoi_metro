"""
Hanoi Metro AI Agent - Hybrid Vector Embedder.
Sinh đồng thời Dense Vector (ngữ nghĩa) và Sparse Vector (từ khóa/trọng số từ vựng) cho từng chunk:
- Hỗ trợ thư viện FlagEmbedding (BAAI/bge-m3) chạy local/GPU.
- Hỗ trợ chế độ API Embedding (Ollama / OpenAI-compatible cấu hình trong .env) kết hợp
  BM25 Lexical Sparse Vectorizer tối ưu cho tiếng Việt và máy cá nhân.
- Nạp và tìm trên Qdrant: src.store.vector.QdrantBranch.
"""

import re
import zlib
import math
import logging
from typing import List, Tuple, Optional, Union
from collections import Counter

from qdrant_client import models
from src.config import settings

logger = logging.getLogger("hanoi_metro.embedder")


class BM25LexicalSparseVectorizer:
    """
    Bộ mã hóa Sparse Vector từ vựng (Lexical/BM25) thuần Python tối ưu hóa cao:
    - Bóc tách từ tiếng Việt và thuật ngữ kỹ thuật đường sắt (mã thiết bị, số hiệu công văn).
    - Ánh xạ từ khóa sang chỉ số nguyên 31-bit (CRC32 hashing) tương thích chuẩn Qdrant Sparse Index.
    - Tính trọng số từ theo thuật toán BM25 Term Weighting để phản ánh chính xác tần suất và độ hiếm.
    """

    # Regex nhận diện từ tiếng Việt, ký tự chữ và số, mã hiệu kỹ thuật
    TOKEN_REGEX = re.compile(r"[\w\d]+", re.UNICODE)

    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_doc_len: float = 150.0):
        self.k1 = k1
        self.b = b
        self.avg_doc_len = avg_doc_len

    @classmethod
    def hash_token(cls, token: str) -> int:
        """Băm từ thành số nguyên dương 31-bit [1, 2^31 - 1] làm Sparse Index."""
        return (zlib.crc32(token.lower().encode("utf-8")) & 0x7FFFFFFF) or 1

    def tokenize(self, text: str) -> List[str]:
        return [t.lower() for t in self.TOKEN_REGEX.findall(text) if len(t) > 1]

    def encode(self, text: str) -> models.SparseVector:
        """Mã hóa văn bản thành Qdrant SparseVector."""
        tokens = self.tokenize(text)
        if not tokens:
            return models.SparseVector(indices=[1], values=[0.0])

        doc_len = len(tokens)
        counts = Counter(tokens)

        indices: List[int] = []
        values: List[float] = []

        # BM25 Term Frequency Weighting
        for token, tf in counts.items():
            token_id = self.hash_token(token)
            # Công thức BM25 Term Weight
            weight = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_len)))
            # Log transform nhẹ để tránh giá trị quá lệch
            score = float(math.log1p(weight))
            indices.append(token_id)
            values.append(score)

        # Sắp xếp indices tăng dần theo yêu cầu của Qdrant SparseVector
        sorted_pairs = sorted(zip(indices, values), key=lambda x: x[0])
        sorted_indices = [p[0] for p in sorted_pairs]
        sorted_values = [p[1] for p in sorted_pairs]

        return models.SparseVector(indices=sorted_indices, values=sorted_values)

    def encode_batch(self, texts: List[str]) -> List[models.SparseVector]:
        return [self.encode(t) for t in texts]


class HybridEmbedder:
    """
    Module sinh Hybrid Vector (Dense + Sparse) cho Hanoi Metro RAG:
    - Nếu có sẵn thư viện FlagEmbedding và mô hình BAAI/bge-m3: sử dụng trực tiếp để sinh cả 2 vector.
    - Nếu không (hoặc cấu hình API qua .env): sử dụng OpenAI/Ollama API cho Dense Vector + BM25 cho Sparse Vector.
    - Hoạt động nhẹ nhàng, tối ưu bộ nhớ RAM/VRAM để chạy ổn định trên máy cá nhân.
    """

    def __init__(self, engine: Optional[str] = None, strict: bool = False):
        # mặc định theo EMBEDDING_ENGINE (api): câu hỏi phải mã hóa giống chỉ mục, không tự đổi khi có FlagEmbedding
        self.engine = (engine or settings.embedding.engine).lower()
        # strict=True: lỗi API embedding thì ném lỗi thay vì lặng lẽ nạp vector băm vào chỉ mục
        self.strict = strict
        self.dimension = settings.embedding.dimension
        self.bge_model = None
        self.lexical_vectorizer = BM25LexicalSparseVectorizer()
        self._init_engine()

    def _init_engine(self) -> None:
        """Khởi tạo engine embedding tương ứng."""
        if self.engine in ("auto", "flag_embedding", "bge-m3"):
            try:
                from FlagEmbedding import BGEM3FlagModel
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                use_fp16 = torch.cuda.is_available()
                logger.info(f"Đang tải mô hình BAAI/bge-m3 qua FlagEmbedding (device={device}, fp16={use_fp16})...")
                self.bge_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=use_fp16, device=device)
                self.engine = "flag_embedding"
                logger.info("Đã nạp thành công BAAI/bge-m3 FlagEmbedding!")
                return
            except Exception as e:
                if self.engine == "flag_embedding":
                    raise RuntimeError(f"Không thể khởi tạo FlagEmbedding: {e}")
                logger.info(f"FlagEmbedding chưa sẵn sàng ({e}). Chuyển sang chế độ API Embedding ({settings.embedding.model_name}) + BM25 Lexical Sparse.")

        self.engine = "api"
        logger.info(f"Sử dụng API Embedding: URL={settings.embedding.base_url}, Model={settings.embedding.model_name}, Dim={self.dimension}")

    def _generate_fallback_dense_vector(self, text: str) -> List[float]:
        """Tạo dense vector dự phòng bằng Feature Hashing chuẩn hóa khi API chưa bật."""
        vec = [0.0] * self.dimension
        words = re.findall(r"[\w\d]+", text.lower())
        if not words:
            return vec
        for word in words:
            h = zlib.crc32(word.encode("utf-8"))
            idx = h % self.dimension
            sign = 1.0 if (h & 0x10000) else -1.0
            vec[idx] += sign

        # Chuẩn hóa L2 norm
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def encode_dense_api(self, texts: List[str]) -> List[List[float]]:
        """Sinh Dense Vector qua OpenAI-compatible API client (Ollama/vLLM/OpenAI)."""
        client = settings.get_embedding_client()
        try:
            response = client.embeddings.create(
                input=texts,
                model=settings.embedding.model_name
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            if self.strict:
                raise RuntimeError(f"Embedding API ({settings.embedding.model_name}) lỗi: {e}") from e
            logger.warning(f"Lỗi khi gọi embedding API: {e}. Sử dụng vector mã hóa dự phòng.")
            return [self._generate_fallback_dense_vector(t) for t in texts]

    def encode(self, texts: Union[str, List[str]]) -> Tuple[List[List[float]], List[models.SparseVector]]:
        """
        Sinh đồng thời Dense Vector và Sparse Vector cho danh sách văn bản.
        Trả về: (dense_vectors, sparse_vectors)
        """
        is_single = isinstance(texts, str)
        text_list = [texts] if is_single else texts

        if not text_list:
            return [], []

        # 1. Chế độ BAAI/bge-m3 qua FlagEmbedding
        if self.engine == "flag_embedding" and self.bge_model is not None:
            try:
                output = self.bge_model.encode(
                    text_list,
                    return_dense=True,
                    return_sparse=True,
                    max_length=4096
                )
                dense_vecs = [v.tolist() for v in output["dense_vecs"]]
                sparse_vecs: List[models.SparseVector] = []

                for weights_dict in output["lexical_weights"]:
                    indices: List[int] = []
                    values: List[float] = []
                    for k, val in weights_dict.items():
                        # Key có thể là token id dạng string hoặc int
                        try:
                            t_idx = int(k)
                        except ValueError:
                            t_idx = (zlib.crc32(str(k).encode("utf-8")) & 0x7FFFFFFF) or 1
                        indices.append(t_idx)
                        values.append(float(val))

                    # Sắp xếp indices theo thứ tự tăng dần
                    sorted_pairs = sorted(zip(indices, values), key=lambda x: x[0])
                    s_indices = [p[0] for p in sorted_pairs]
                    s_values = [p[1] for p in sorted_pairs]
                    sparse_vecs.append(models.SparseVector(indices=s_indices, values=s_values))

                return dense_vecs, sparse_vecs
            except Exception as e:
                logger.warning(f"Lỗi khi encode bằng FlagEmbedding: {e}. Chuyển sang fallback API.")

        # 2. Chế độ API Embedding + BM25 Lexical Sparse
        dense_vecs = self.encode_dense_api(text_list)
        sparse_vecs = self.lexical_vectorizer.encode_batch(text_list)
        return dense_vecs, sparse_vecs

    def encode_query(self, query: str) -> Tuple[List[float], models.SparseVector]:
        """Sinh Dense và Sparse Vector cho một câu truy vấn."""
        dense_vecs, sparse_vecs = self.encode([query])
        return dense_vecs[0], sparse_vecs[0]
