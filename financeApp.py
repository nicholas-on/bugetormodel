import pdfplumber
import pandas as pd
import re
import os
from pathlib import Path
import shutil
import torch
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from modelTraining import TextClassifier
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
#ingest pdf given into a table, predict label with model when found

idx_to_label = {
    0: "Income / Transfer-In",
    1: "Groceries",
    2: "Dining & Coffee",
    3: "Fuel / Gas",
    4: "Shopping / Retail",
    5: "Entertainment",
    6: "Bills",
    7: "Other"
}

def extract_transactions_from_pdf(pdf_path):
    print("extract")
    transactions = []
    file_name = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                lines = text.split("\n")
                #table should be Date_Activity, Amount, Balance, where this should be the order
                    #MM/DD ... PURCHASE...  120.00- 4726.60 \n
                    #Description
                    #there should be a reliable way to process the table, maybe split by \t
                            
                # Variables to track multi-line transactions
                current_date = None
                current_description = ""

                for line in lines:
                    check = "Statement Date: "
                    if check in line and file_name == "":
                        f = line.split(check, 1)[1] #save date with year as filename
                        file_name = f.replace("/", "_")
                        continue
                    # Match transaction date (MM/DD/YY or MM/DD/YYYY)
                    date_match = re.match(r'(\d{1,2}/\d{1,2})', line) #this is just mm/dd
                    amount_match = re.search(r'(\d+\.\d{2}-?)', line)
                    if date_match and amount_match:
                        # Store previous transaction if it exists
                        if current_date and current_description:
                            if "Balance Forward" not in current_description:
                                #remove the word Debit card
                                r = current_description.replace("DEBITCARD", "")
                                letters_only = re.sub(r'[^A-Za-z ]+', '', r)
                                s =letters_only.strip()
                                transactions.append([current_date, s, current_amount])

                        # Start new transaction
                        current_date = date_match.group(1)
                        current_description = line[date_match.end():amount_match.start()].strip()
                        if '-' in amount_match.group(1): #UWCU lists negative transactions as 8.00-, rotate - to front
                            current_amount = float(amount_match.group(1)[-1] + amount_match.group(1)[:-1])
                            
                        else:
                            current_amount = float(amount_match.group(1))  # Convert amount to float

                    elif current_date:
                        # If no new date, append to description (handles multi-line descriptions)
                        current_description += " " + line.strip()

                # Append last transaction
                if current_date and current_description:
                    r = current_description.replace("DEBITCARD", "")
                    letters_only = re.sub(r'[^A-Za-z ]+', '', r)
                    s =letters_only.strip()
                    transactions.append([current_date, s, current_amount])

    return transactions, file_name
  
def process_and_predict(df):
  scaler = joblib.load("scaler.pkl")
  df[["amount_norm"]] = scaler.transform(df[["amount"]])
  amounts = torch.tensor(df["amount_norm"].values, dtype=torch.float32).unsqueeze(1)
  model_name = "all-MiniLM-L6-v2"
  embedder = SentenceTransformer(model_name)
  desc_embeddings = embedder.encode(df["description"].tolist(), convert_to_tensor=True)
  inputs = torch.cat([desc_embeddings, amounts], dim=1)
  
  return df, inputs

full_path = './statements/eStmt_2025-06-04.pdf'
transactions, file_name = extract_transactions_from_pdf(full_path)
df = pd.DataFrame(transactions, columns=["date", "description", "amount"])
new_row = pd.DataFrame([{'date': '05/09',  'description': 'WOODMANS GAS', 'amount': -44.00, 'amount_norm': -2.00}])
new_row2 = pd.DataFrame([{'date': '05/09',  'description': 'Madison Skin Specialist', 'amount': -752.0, 'amount_norm': -0.714701}])
df = pd.concat([df, new_row])
df = pd.concat([df, new_row2])
df, inputs = process_and_predict(df)
label_to_idx = {v: k for k, v in idx_to_label.items()}

print(df.head())
embedding_dim = 385 #for sentence-transformer, desc_embedding is 364 + 1 for amount
hidden_dim = 128
num_classes = 8
model = TextClassifier(embedding_dim, hidden_dim, num_classes)
model.load_state_dict(torch.load("best_model1.pt"))  # or whatever your saved model is
model.eval()

label_encoder = joblib.load("label_encoder.pkl")
idx_to_label = {i: l for i, l in enumerate(label_encoder.classes_)}
with torch.no_grad():
  logits = model(inputs)
  preds = torch.argmax(logits, dim=1)
  df["predicted_labels"] = [idx_to_label[idx.item()] for idx in preds]

 
grouped = df.groupby("predicted_labels")["amount"].sum().sort_values(ascending=False)
other_df = df[df["predicted_labels"] == "Other"]
print(other_df)
bills_df = df[df["predicted_labels"] == "Bills"]
print(bills_df)
come_df = df[df["predicted_labels"] == "Income / Transfer-In"]
print(come_df)

# Plotting
plt.figure(figsize=(10, 6))
grouped.plot(kind="bar")
plt.title("Total Transaction Amount by Predicted Category")
plt.ylabel("Total Amount ($)")
plt.xlabel("Category")
plt.xticks(rotation=45)
plt.tight_layout()
#plt.show()

#TODO find low confidence guesses, give user option to classify
#TODO: user can select common bills, transaction, that can be hardcoded
#TODO: classify more bills
#TODO: make dataset of commonwords associated with sections, i.e "cafe" in food
#TODO: one of GPT's datasets was not negative and im sure this threw off the model. Change that, any positive transaction is income
#TODO: do normal coding things to find total spent, total income, what days the most spending happens, how much could be saved, totals for each