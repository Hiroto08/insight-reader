import os
from dotenv import load_dotenv

# 2026年版の標準的なインポート
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. 環境設定
load_dotenv()

def format_docs(docs):
    """取得したドキュメントを一つの文字列に整形する関数"""
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    # 2. 外部知識（ベクトルストア）のロード
    # 2026年時点でも、ローカル環境でのプロトタイプには FAISS が最適です
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    if not os.path.exists("faiss_index"):
        print("エラー: 'faiss_index' が見つかりません。先にベクトルストアを作成してください。")
        return

    vectorstore = FAISS.load_local(
        "faiss_index", 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 3. LLM と プロンプト の設定
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    template = """あなたは提供された資料の内容に基づいて回答する専門家です。
資料にある情報を正確に使用してください。答えが載っていない場合は正直に「わかりません」と伝えてください。

{context}

質問: {input}
"""
    prompt = ChatPromptTemplate.from_template(template)

    # 4. LCEL (LangChain Expression Language) によるチェーン構築
    # 2026年版では、この「|」（パイプ）で処理を繋ぐ書き方が標準です
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 5. アプリケーションの実行
    print("--- InsightReader (2026 Modern Edition) ---")
    query = input("PDFの内容について質問してください: ")
    
    if query:
        # チェーンを呼び出す
        response = rag_chain.invoke(query)
        
        print("\n[AIの回答]")
        print(response)

if __name__ == "__main__":
    main()