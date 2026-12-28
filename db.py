import sqlite3
from datetime import datetime

#the database file lives next to the app, and it is in .gitignore
DB_NAME = 'rag_history.db'

#open a connection to the database file
def Get_Connection():
    connection = sqlite3.connect(DB_NAME)
    connection.row_factory = sqlite3.Row  #so a row can be read by column name
    connection.execute('PRAGMA foreign_keys = ON')  #sqlite needs this to enforce the foreign key
    return connection

#create the two tables if they are not there yet
def Create_Tables():
    connection = Get_Connection()
    cursor = connection.cursor()

    #one row for every pdf uploaded
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            uploaded_at TEXT NOT NULL
        )
    ''')

    #one row for every question asked, linked to its pdf
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            asked_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents (id)
        )
    ''')

    connection.commit()
    connection.close()

#save one pdf and return the id that sqlite gave it
def Save_Document(filename, page_count):
    connection = Get_Connection()
    cursor = connection.cursor()
    cursor.execute(
        'INSERT INTO documents (filename, page_count, uploaded_at) VALUES (?, ?, ?)',
        (filename, page_count, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    connection.commit()
    document_id = cursor.lastrowid  #the id of the row we just inserted
    connection.close()
    return document_id

#save one question and link it to its pdf
def Save_Question(document_id, question):
    connection = Get_Connection()
    connection.execute(
        'INSERT INTO questions (document_id, question, asked_at) VALUES (?, ?, ?)',
        (document_id, question, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    connection.commit()
    connection.close()

#query 1: SELECT with WHERE
#the questions of one pdf, oldest first
def Get_Document_Questions(document_id):
    connection = Get_Connection()
    rows = connection.execute(
        '''SELECT question, asked_at
           FROM questions
           WHERE document_id = ?
           ORDER BY asked_at''',
        (document_id,)
    ).fetchall()
    connection.close()
    return rows

#query 2: SELECT with ORDER BY
#every pdf that was uploaded, newest first
def Get_Documents():
    connection = Get_Connection()
    rows = connection.execute(
        '''SELECT id, filename, page_count, uploaded_at
           FROM documents
           ORDER BY uploaded_at DESC, id DESC'''
    ).fetchall()
    connection.close()
    return rows

#query 3: JOIN
#the last 10 questions, each one with the name of the pdf it came from
def Get_Recent_Questions(limit=10):
    connection = Get_Connection()
    rows = connection.execute(
        '''SELECT q.question, q.asked_at, d.filename
           FROM questions AS q
           JOIN documents AS d ON d.id = q.document_id
           ORDER BY q.asked_at DESC, q.id DESC
           LIMIT ?''',
        (limit,)
    ).fetchall()
    connection.close()
    return rows

#query 4: LEFT JOIN with GROUP BY
#how many questions each pdf got, the busiest first
def Get_Question_Counts():
    connection = Get_Connection()
    rows = connection.execute(
        '''SELECT d.filename, COUNT(q.id) AS question_count
           FROM documents AS d
           LEFT JOIN questions AS q ON q.document_id = d.id
           GROUP BY d.id, d.filename
           ORDER BY question_count DESC'''
    ).fetchall()
    connection.close()
    return rows
