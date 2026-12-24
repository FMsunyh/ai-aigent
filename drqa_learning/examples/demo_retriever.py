from drqa.retriever import Retriever


documents = [
    {
        "id": 1,
        "text": "Python is a programming language"
    },
    {
        "id": 2,
        "text": "FastAPI is a Python web framework"
    },
    {
        "id": 3,
        "text": "Machine learning uses algorithms"
    },
    {
        "id": 4,
        "text": "Deep learning is a branch of machine learning"
    },
    {
        "id": 5,
        "text": "Django is another Python web framework"
    }
]


retriever = Retriever(n_features=2 ** 16)

# 构建索引
retriever.index(documents)

# 执行查询
query = "Python web framework"

results = retriever.search(
    query=query,
    top_k=3
)

print(f"\nQuery: {query}")
print("=" * 60)

for item in results:

    print(f"Document ID: {item['id']}")

    print(f"Score: {item['score']:.4f}")

    print(f"Text: {item['text']}")

    print("-" * 60)
