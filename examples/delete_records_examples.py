# examples/delete_records_examples.py
from dotenv import load_dotenv

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.vector_stores.types import FilterOperator, MetadataFilters
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.zeusdb import ZeusDBVectorStore

load_dotenv()

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.llm = OpenAI(model="gpt-4")

vector_store = ZeusDBVectorStore(dim=1536, distance="cosine", index_type="hnsw")
storage_context = StorageContext.from_defaults(vector_store=vector_store)

documents = [
    Document(
        text="Document A1 from project Alpha",
        metadata={"project": "alpha", "version": 1},
        doc_id="doc_alpha_1",
    ),
    Document(
        text="Document A2 from project Alpha",
        metadata={"project": "alpha", "version": 2},
        doc_id="doc_alpha_2",
    ),
    Document(
        text="Document B1 from project Beta",
        metadata={"project": "beta", "version": 1},
        doc_id="doc_beta_1",
    ),
]

index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)

print("=== ZeusDB Delete Operation Tests ===\n")

# Show initial state
retriever = index.as_retriever(similarity_top_k=10)
results = retriever.retrieve("document")
initial_count = vector_store.get_vector_count()

print(f"Initial state: {len(results)} documents, {initial_count} vectors")
for node in results:
    print(f"  - {node.node.ref_doc_id} (node_id: {node.node.node_id[:8]}...)")

# Test 1: delete_ref_doc() by ref_doc_id
print("\n" + "=" * 60)
print("Test 1: Delete by ref_doc_id")
print("=" * 60)

before_count = vector_store.get_vector_count()
index.delete_ref_doc(ref_doc_id="doc_alpha_1", delete_from_docstore=True)
after_count = vector_store.get_vector_count()
remaining_docs = {node.node.ref_doc_id for node in retriever.retrieve("document")}

if after_count == before_count - 1 and "doc_alpha_1" not in remaining_docs:
    print(f"✅ PASS: doc_alpha_1 removed ({before_count} → {after_count} vectors)")
else:
    print(f"❌ FAIL: Expected doc_alpha_1 gone, got {sorted(remaining_docs)}")

# Test 2: delete_nodes() by ID - Should work
print("\n" + "=" * 60)
print("Test 2: Delete by Node ID")
print("=" * 60)

results = retriever.retrieve("document")
before_count = vector_store.get_vector_count()

if results:
    node_to_delete = results[0]
    node_id = node_to_delete.node.node_id
    ref_doc_id = node_to_delete.node.ref_doc_id

    print(f"Before: {before_count} vectors")
    print(f"Deleting: {ref_doc_id} (node: {node_id[:8]}...)")

    vector_store.delete_nodes(node_ids=[node_id])

    after_count = vector_store.get_vector_count()
    new_results = retriever.retrieve("document")

    print(f"After: {after_count} vectors, {len(new_results)} retrievable documents")

    if after_count == before_count - 1:
        print(f"✅ PASS: Vector count decreased ({before_count} → {after_count})")
    else:
        print(f"❌ FAIL: Expected {before_count - 1}, got {after_count}")

    if len(new_results) == len(results) - 1:
        print(
            f"✅ PASS: Retrievable docs decreased ({len(results)} → {len(new_results)})"
        )
    else:
        print(f"❌ FAIL: Expected {len(results) - 1} docs, got {len(new_results)}")

# Test 3: delete_nodes() with filters
print("\n" + "=" * 60)
print("Test 3: Delete with Filters")
print("=" * 60)

filters = MetadataFilters.from_dicts(
    [{"key": "project", "value": "beta", "operator": FilterOperator.EQ}]
)

before_count = vector_store.get_vector_count()
vector_store.delete_nodes(filters=filters)
after_count = vector_store.get_vector_count()
remaining_projects = {
    node.node.metadata.get("project") for node in retriever.retrieve("document")
}

if "beta" not in remaining_projects:
    print(f"✅ PASS: Project beta removed ({before_count} → {after_count} vectors)")
else:
    print(f"❌ FAIL: Expected project beta gone, got {sorted(remaining_projects)}")

# Summary
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("✅ delete_ref_doc(ref_doc_id='...') removes a document's nodes")
print("✅ delete_nodes(node_ids=[...]) removes nodes by ID")
print("✅ delete_nodes(filters=...) removes the nodes that match the filters")
