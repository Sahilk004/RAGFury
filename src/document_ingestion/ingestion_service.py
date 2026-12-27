
import os
import uuid

from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from src.document_ingestion.document_processor import DocumentProcessor

load_dotenv()


class IngestionService:

    def __init__(self, data_directory: Path):

        self.data_directory = data_directory
        self.document_processor = None

        self.collection_name = os.getenv(
            "QDRANT_COLLECTION",
            "ragfury_documents"
        )

        self.dense_model = os.getenv(
            "QDRANT_DENSE_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.sparse_model = os.getenv(
            "QDRANT_SPARSE_MODEL",
            "Qdrant/bm25"
        )

        self.dense_vector_name = os.getenv(
            "QDRANT_DENSE_VECTOR_NAME", ""
        )

        self.sparse_vector_name = os.getenv(
            "QDRANT_SPARSE_VECTOR_NAME",
            "langchain-sparse"
        )

        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            cloud_inference=True,
            timeout=120
        )

    def initialize(self):

        if not self.data_directory.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_directory}"
            )

        # Initialize the original semantic chunker
        self.document_processor = DocumentProcessor(
            model_name="all-MiniLM-L6-v2",
            threshold=0.6
        )

        # Create the collection if it does not exist
        if not self.client.collection_exists(
            self.collection_name
        ):

            self.client.create_collection(
                collection_name=self.collection_name,

                vectors_config={
                    self.dense_vector_name: models.VectorParams(
                        size=384,
                        distance=models.Distance.COSINE
                    )
                },

                sparse_vectors_config={
                    self.sparse_vector_name: models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                }
            )

            print("Qdrant collection created successfully.")

        else:
            print("Qdrant collection already exists.")

    def ingest_pdf(self, pdf_path: Path):

        print(f"Processing PDF: {pdf_path.name}")

        chunks = self.document_processor.process_pdf(
            pdf_path
        )

        if not chunks:
            return 0

        points = []

        for index, chunk in enumerate(chunks):

            text = chunk.page_content

            if not text.strip():
                continue

            point_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{pdf_path.name}:{index}"
            ))

            point = models.PointStruct(
                id=point_id,

                vector={
                    self.dense_vector_name: models.Document(
                        text=text,
                        model=self.dense_model
                    ),

                    self.sparse_vector_name: models.Document(
                        text=text,
                        model=self.sparse_model
                    )
                },

                payload={
                    "page_content": text,
                    "metadata": chunk.metadata
                }
            )

            points.append(point)

        # Upload chunks in small batches
        batch_size = 16

        for start in range(0, len(points), batch_size):

            batch = points[start:start + batch_size]

            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True
            )

            print(
                f"Uploaded {min(start + batch_size, len(points))}"
                f"/{len(points)} chunks"
            )

        return len(points)

    def ingest_all(self):

        total_chunks = 0

        pdf_files = sorted(
            self.data_directory.glob("*.pdf")
        )

        for pdf_file in pdf_files:
            total_chunks += self.ingest_pdf(pdf_file)

        return total_chunks
