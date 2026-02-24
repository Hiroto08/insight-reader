import streamlit as st
import os
from dotenv import load_dotenv

# 2026年版標準インポート
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --- ページ設定 ---
st.set_page_config(page_title="InsightReader", page_icon="📖")
st.title("📖 InsightReader")
st.caption("PDFの内容に基づいて回答するデータサイエンス・アシスタント")

# --- RAGエンジンの準備 ---
@st.cache_resource # 初回のみロードしてキャッシュする
def load_rag_chain():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    template = """提供された資料のみに基づいて回答してください。
    資料にない場合は「不明です」と答えてください。
    
    {context}
    
    質問: {input}"""
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 2026年標準：LCELパイプライン
    return (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

if not os.path.exists("faiss_index"):
    st.error("先に vector_store_creator.py を実行してインデックスを作成してください。")
    st.stop()

rag_chain = load_rag_chain()

# --- チャットインターフェース ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# 過去のメッセージを表示
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ユーザー入力
if prompt_text := st.chat_input("金融レポートやDS論文について質問してください"):
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    # AIの回答生成
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            response = rag_chain.invoke(prompt_text)
            st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})