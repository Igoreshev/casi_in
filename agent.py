import pandas as pd
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# загружаю датасет курсов
df = pd.read_csv('courses.csv')

# Объединяем колонки в единый текстовый блок для лучшей векторизации
df['page_content'] = df.apply(
    lambda row: f"Курс: {row['title']}. Описание: {row['description']}. Для кого: {row['target_roles']}. Уровень: {row['level']}", 
    axis=1
)

# Загружаем DataFrame в формат документов LangChain
loader = DataFrameLoader(df, page_content_column="page_content")
docs = loader.load()

# создание векторного индекса
# Используем легкую локальную модель для эмбеддингов
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# cоздаем локальную базу в папке ./chroma_db
vectorstore = Chroma.from_documents(
    documents=docs, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)

# Настраиваем retriever (искать топ-3 самых релевантных курса)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# Подключаемся к локальной модели через Ollama
llm = Ollama(model="llama3", temperature=0.0)

# Системный промпт Агента
template = """
Ты — строгий корпоративный Агент-Наставник. 
ТВОЕ ГЛАВНОЕ ПРАВИЛО: Ты должен рекомендовать курсы ИСКЛЮЧИТЕЛЬНО из блока "База доступных курсов", предоставленного ниже. 
КАТЕГОРИЧЕСКИ ЗАПРЕЩАЕТСЯ упоминать сторонние платформы (Coursera, Udemy, FreeCodeCamp и т.д.), книги или внешние ресурсы.
Если в базе нет подходящего курса для должности сотрудника, честно скажи: "В нашей внутренней базе пока нет подходящих курсов для вашего профиля".

База доступных курсов (Используй только их):
{context}

Сотрудник пишет:
{question}

Отвечай кратко, по делу и на русском языке.
Ответ:
"""
prompt = PromptTemplate.from_template(template)

# cобираем RAG-цепочку (Chain)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


if __name__ == "__main__":
    
    # Симулируем профиль и запрос новичка
    new_employee_query = "Привет! Я Джуниор Фронтенд разработчик. Что мне нужно изучить в первую очередь?"
    
    found_docs = retriever.invoke(new_employee_query)
    for i, doc in enumerate(found_docs):
        print(f"Найдено {i+1}: {doc.page_content}")
    print("-" * 30 + "\n")

    print(f"Запрос сотрудника: {new_employee_query}\n")

    response = rag_chain.invoke(new_employee_query)
    
    print(response)