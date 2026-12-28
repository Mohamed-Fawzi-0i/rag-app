from google import genai
import streamlit as st
import os
import faiss
import numpy as np
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
import db

try:
    api = st.secrets['GOOGLE_API_KEY']
except Exception:
    api = os.environ.get('GOOGLE_API_KEY', '')

st.title('RAG Application Using Gemini AI')

#create the database file and the two tables if they are not there
db.Create_Tables()

#configure google generative ai
if api:
    client = genai.Client(api_key=api)
else:
    st.error('Your API is Not Found')

#function to generate text using google API
def Generate_Text(text):
    #call generative model from google AI
    response = client.models.generate_content(
        model='gemini-helium',
        contents=text,
    )
    #return response from Gemini
    return response.text

if 'messages' not in st.session_state:
    st.session_state.messages = []

#display all messages
for message in st.session_state.messages:
    with st.chat_message(message['role']):  #role: user / assistant
        st.markdown(message['content'])  #content : user_input / response from model

#upload pdf file
upload_file = st.file_uploader('Choose a file...', type=['pdf'])

if upload_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tempfile:
        tempfile.write(upload_file.read())  #read and write a copy from the pdf
        tempfile_path = tempfile.name

    loader = PyPDFLoader(tempfile_path)
    documents = loader.load()

    #st.write(documents)

    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    #create embedding
    text = [doc.page_content for doc in documents]
    embeddings = embedding_model.encode(text, show_progress_bar=True)
    embedding_matrix = np.array(embeddings)
    #st.write(embedding_matrix)

    index = faiss.IndexFlatL2(embedding_matrix.shape[1])
    index.add(embedding_matrix)
    st.success('PDF Processed Successfully.')

    #save the pdf in the database, once for each new file
    #(streamlit runs this whole script again on every click, so without this check
    #the same pdf would be inserted again and again)
    if st.session_state.get('current_file') != upload_file.name:
        document_id = db.Save_Document(upload_file.name, len(documents))
        st.session_state.current_file = upload_file.name  #name of the pdf in the database
        st.session_state.document_id = document_id  #id of its row in documents

    user_input = st.chat_input('Please Enter Your Text...')

    if user_input:
        #display user message
        with st.chat_message('user'):
            st.markdown(user_input)
        st.session_state.messages.append({'role': 'user', 'content': user_input})

        #save the question in the database, linked to this pdf
        db.Save_Question(st.session_state.document_id, user_input)

        question_embedding = embedding_model.encode([user_input])

        k = 1
        distances, indicies = index.search(question_embedding, k)
        similar_doc = [documents[i] for i in indicies[0]]

        context = ""

        for i, doc in enumerate(similar_doc):
            context += doc.page_content + '\n'

        prompt = f'You are an assistant who retrieves answer based in the following content: {context}\nQuestion: {user_input}'

        #generate response from google gemini API
        with st.chat_message('assistant'):
            message_placeholder = st.empty()
            with st.spinner('Generating Response....'):
                response_text = Generate_Text(prompt)
                message_placeholder.markdown(f'{response_text}')
            st.session_state.messages.append({'role': 'assistant', 'content': response_text})

else:
    st.write('Please, Upload a PDF File.')

#sidebar: the history comes from the database, not from the session
with st.sidebar:
    st.header('History')

    st.subheader('Uploaded PDFs')
    uploaded_pdfs = db.Get_Documents()
    if uploaded_pdfs:
        for row in uploaded_pdfs:
            st.write(f"{row['filename']} — {row['page_count']} pages — {row['uploaded_at']}")
    else:
        st.write('No PDFs yet.')

    st.subheader('Questions per PDF')
    question_counts = db.Get_Question_Counts()
    if question_counts:
        for row in question_counts:
            word = 'question' if row['question_count'] == 1 else 'questions'
            st.write(f"{row['filename']} — {row['question_count']} {word}")
    else:
        st.write('No questions yet.')

    st.subheader('Recent questions')
    recent_questions = db.Get_Recent_Questions()
    if recent_questions:
        for row in recent_questions:
            st.write(f"{row['question']} — {row['filename']} — {row['asked_at']}")
    else:
        st.write('No questions yet.')

    #the questions of the pdf that is open right now
    if st.session_state.get('document_id') and upload_file is not None:
        st.subheader(f"Questions about {upload_file.name}")
        for row in db.Get_Document_Questions(st.session_state.document_id):
            st.write(f"{row['question']} — {row['asked_at']}")
