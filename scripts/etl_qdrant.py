import argparse
import asyncio
import glob
import json
import logging
import os
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

sys.path.append(os.getcwd())

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import models
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.retrieval.client import QdrantKnowledgeClient
from app.retrieval.embeddings import create_embedding_model
from app.retrieval.sparse_embedder import SparseTextEmbedder

logger = logging.getLogger(__name__)
BATCH_SIZE = 32
_RETRY_DECORATOR = retry(
    stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10)
)


@_RETRY_DECORATOR
async def embed_dense_with_retry(texts: list[str]) -> list[list[float]]:
    """Generate dense embeddings with retry."""
    return await create_embedding_model().aembed_documents(texts)


@_RETRY_DECORATOR
async def embed_sparse_with_retry(
    sparse_embedder: SparseTextEmbedder, texts: list[str]
) -> list[models.SparseVector]:
    """Generate sparse embeddings with retry."""
    return await sparse_embedder.aembed(texts)


@_RETRY_DECORATOR
async def upsert_with_retry(qdrant_client: QdrantKnowledgeClient, points: list[models.PointStruct]):
    """Upsert points to Qdrant with retry."""
    await qdrant_client.upsert_chunks(points)


@_RETRY_DECORATOR
async def recreate_with_retry(qdrant_client: QdrantKnowledgeClient):
    """Recreate Qdrant collection with retry."""
    await qdrant_client.recreate_collection()


def load_documents(file_path: str) -> list[Document]:
    """Load documents from file based on extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".md", ".txt"]:
        return TextLoader(file_path, encoding="utf-8").load()
    elif ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext == ".json":
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        text = json.dumps(data, ensure_ascii=False)
        return [Document(page_content=text, metadata={"source": file_path})]
    else:
        raise ValueError(f"Unsupported file type: {ext}")


async def process_file(
    file_path: str,
    source_name: str,
    qdrant_client: QdrantKnowledgeClient,
    sparse_embedder: SparseTextEmbedder,
    start_id: int,
    manifest: list[dict] | None = None,
) -> tuple[int, bool]:
    """Process a single file: load, split, embed, upsert."""
    print(f"🚀 [Start] Processing file: {source_name}")
    next_id = start_id
    try:
        docs = load_documents(file_path)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        )
        split_docs = text_splitter.split_documents(docs)
        total_chunks = len(split_docs)
        print(f"  📄 Split complete: {total_chunks} chunks")
        if total_chunks == 0:
            print("  ⚠️ Warning: file is empty or unreadable")
            return next_id, True

        for i in range(0, total_chunks, BATCH_SIZE):
            batch_docs = split_docs[i : i + BATCH_SIZE]
            batch_texts = []
            batch_metas = []
            for idx, doc in enumerate(batch_docs):
                cleaned = doc.page_content.strip()
                if cleaned:
                    batch_texts.append(cleaned)
                    page = doc.metadata.get("page", 0) + 1
                    batch_metas.append({"page": page, "chunk_index": i + idx})

            if not batch_texts:
                print(f"  ⚠️ Skipping empty batch {i}")
                continue

            print(
                f"  🧠 Embedding batch {i // BATCH_SIZE + 1} (valid chunks: {len(batch_texts)})..."
            )
            dense_vectors, sparse_vectors = await asyncio.gather(
                embed_dense_with_retry(batch_texts),
                embed_sparse_with_retry(sparse_embedder, batch_texts),
            )

            points = []
            for j, text in enumerate(batch_texts):
                points.append(
                    models.PointStruct(
                        id=str(
                            uuid5(
                                NAMESPACE_URL,
                                f"ecomcare:{source_name}:{batch_metas[j]['page']}:{batch_metas[j]['chunk_index']}",
                            )
                        ),
                        vector={
                            "dense": dense_vectors[j],
                            "sparse": sparse_vectors[j],
                        },
                        payload={
                            "content": text,
                            "source": source_name,
                            "meta_data": batch_metas[j],
                        },
                    )
                )
                next_id += 1

            await upsert_with_retry(qdrant_client, points)
            if manifest is not None:
                manifest.extend({"chunk_id": str(point.id), **point.payload} for point in points)

        print(f"✅ [Done] {source_name} processed")
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(f"❌ [Error] Failed to process file {file_path}")
        return next_id, False
    return next_id, True


async def main(
    base_dir: str = "data/knowledge",
    recreate: bool = False,
    manifest_path: str = "data/knowledge_chunks.jsonl",
):
    """Main ETL entrypoint."""
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Data directory not found: {base_dir}")

    if Path(base_dir).resolve() == Path("data").resolve():
        raise ValueError(
            "Use data/knowledge; indexing data/ would leak evaluation and few-shot records"
        )

    all_files = []
    for ext in ["*.txt", "*.md", "*.json", "*.pdf"]:
        all_files.extend(glob.glob(os.path.join(base_dir, "**", ext), recursive=True))

    print(f"📂 Found {len(all_files)} files to process...")

    qdrant_client = QdrantKnowledgeClient(
        url=settings.QDRANT_URL,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        api_key=settings.QDRANT_API_KEY.get_secret_value() if settings.QDRANT_API_KEY else None,
    )
    try:
        if recreate:
            await recreate_with_retry(qdrant_client)
        else:
            await qdrant_client.ensure_collection()
        sparse_embedder = SparseTextEmbedder()

        all_files.sort()
        next_id = 0
        manifest = []
        failed_files = []
        for file_path in all_files:
            source_name = Path(file_path).relative_to(Path(base_dir)).as_posix()
            next_id, success = await process_file(
                file_path, source_name, qdrant_client, sparse_embedder, next_id, manifest
            )
            if not success:
                failed_files.append(source_name)

        if failed_files:
            raise RuntimeError(f"ETL failed for files: {failed_files}")

        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(
            path.write_text,
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest),
            encoding="utf-8",
        )

        print(f"✅ All files processed, total {next_id} chunks written")
    finally:
        await qdrant_client.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL knowledge documents to Qdrant")
    parser.add_argument(
        "--dir",
        default="data/knowledge",
        help="Knowledge-only directory; excludes evaluation/prompt datasets",
    )
    parser.add_argument(
        "--recreate", action="store_true", help="Explicitly rebuild the knowledge collection"
    )
    parser.add_argument("--no-recreate", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--manifest",
        default="data/knowledge_chunks.jsonl",
        help="Chunk IDs for retrieval labelling",
    )
    args = parser.parse_args()
    asyncio.run(
        main(
            base_dir=args.dir,
            recreate=args.recreate and not args.no_recreate,
            manifest_path=args.manifest,
        )
    )
