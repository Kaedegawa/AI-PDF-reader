import streamlit as st
from pypdf import PdfReader
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama


st.title("PDF Reader")


#----------Uploading PDF

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type = ["pdf"]
    )

#----------



    
#----------Extract Text Function  
    
def Extract_Text(file):
    
    if file is not None:
        
        #Reads through the pdf and stores it in a variable
        reader = PdfReader(file)
        
        #create an empty variable
        full_text = ""
        
        #loops through the pages
        for page in reader.pages:
            
            #Extract text from each page
            text = page.extract_text()
            
            #Add the extracted text into the full text variable
            full_text += text + "\n"
            
            #----------Cleaning Text
            clean_text = full_text.strip()
            
            clean_text = clean_text.replace("\n\n", "\n")
            
            clean_text = clean_text.replace("     ", " ")
            
            #----------
            
        return clean_text
    
#----------
            
            
            
            
            
#----------Chunking Text Function   

#create the chunker function
def chunker(text, chunk_size):
    
    #create empty list
    chunks = []
    
    #takes a string and splits each word into its own string
    words = text.split()
    
    #loops through the given text
    for i in range(0, len(words), chunk_size):
        
        #takes a slice of the word list
        chunk = words[i:i + chunk_size]
        
        #adds it back into the sentence
        chunk_text = " ".join(chunk)
        
        chunks.append(chunk_text)
    
    #returns the chunks variable as output
    return chunks

#----------End of Chunker Function






#----------Embeddings Function

def embeddings(chunks):
    
    #Load Embedding Model
    embeddings_model = OllamaEmbeddings(
        model = "nomic-embed-text"
        )
    
    #convert the chunks into embeddings & stores them into Chroma
    embeddings = embeddings_model.embed_documents(chunks)
    
    return embeddings

    #Embedding is when the AI adds "context" to each chunk

#----------





#----------Store in Vector Database / Retrieve Relevant Chunks

def storeVectorDB(chunks, embeddings, question):
    
    #creates a vector database from Chroma
    vector_store = Chroma.from_texts(
        
        #stores the chunks into the database
        texts = chunks
        
        )
    
    
    #turn the vector database into a searchable retrieval tool.
    retriever = vector_store.as_retriever()
    
    #Retrieve Relevant Chunks
    results = retriever.invoke(question)
    
    return results
    
#----------





#----------AI response function

def answerAI(providedChunks, question):
    prompt = f"""
Use the context provided to answer the question:

Context:
{providedChunks}

Question:
{question}

"""
    
    #Load the AI Model
    model = ChatOllama(model = "llama3.2")
    
    #Generate answer
    response = model.invoke(prompt)

    #Return the answer
    return response.content
    
#----------
    
    
    

#----------Calling Functions
#if st.button("Reset Database"):
    #Chroma().delete_collection()
    #st.write("Database reset!")

if uploaded_file is not None:
    extracted_text = Extract_Text(uploaded_file)
    chunked_text = chunker(extracted_text, 100)
    embeddings = embeddings(chunked_text)
    question = st.text_input("Ask the AI a question: ")
    
    
    if st.button("Submit"):
        if question is not None:
            relevantChunks = storeVectorDB(chunked_text, embeddings, question)
            finalAnswer = answerAI(relevantChunks, question)
            st.write(finalAnswer)
            Chroma().delete_collection()
        
        else:
            st.write("Error: Question is empty")
    

        

#----------




    
        
        
        
        
        
        
        
    
    
