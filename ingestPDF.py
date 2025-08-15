import pdfplumber
import pandas as pd
import re
import os
from pathlib import Path
import shutil

SUBSTRING_MAP = {
    "WOODMANS F": "Groceries",
    "PICK N SAVE": "Groceries",
    "CULVERS": "Dining & Coffee",
    "TACO BELL": "Dining & Coffee",
    "KWIK TRIP": "Dining & Coffee",
    "REFUEL": "Fuel / Gas",
    "UW TS PARKING MOBILE": "Bills",
    "GOODWILL": "Shopping / Retail",
    "SUBWAY": "Dining & Coffee",
    "ANTHEM": "Bills",
    "PAYROLL": "Income / Transfer-In",
    "ACHPAYPAL INST XFER": "Bills",
    "WISC UNIO": "Dining & Coffee",
    "CHANG JIANG": "Dining & Coffee",
    "GOODWILL": "Shopping / Retail",
    "CAPITAL ONE CRCARDPMT": "Bills",
    "GAS EL BILLPAY": "Bills",
    "OF WI DIR DEP": "Income / Transfer-In",
    "MCDONALDS": "Dining & Coffee",
    "PARKING MOBILE": "Bills",
    "HEALTH AM PAY": "Income / Transfer-In",
    "TO MARK ONEILL": "Bills",
    "FRUGAL MUSE": "Shopping / Retail",
    "SVDP": "Shopping / Retail",
    "PURCHASE BP": "Dining & Coffee",
}

DOCS_DIR        = Path("statements")          # incoming PDFs
PROCESSED_DIR   = Path("processed")     # where original PDFs go after ingest
DATA_DIR        = Path("cleanedData")

CODES = {
    0: "Income / Transfer-In",
    1: "Groceries",
    2: "Dining & Coffee",
    3: "Fuel / Gas",
    4: "Shopping / Retail",
    5: "Entertainment",
    6: "Bills",
    7: "Other"
}
def auto_label(description: str) -> str | None:
    desc_upper = description.upper()
    for substr, label in SUBSTRING_MAP.items():
        if substr in desc_upper:
            return label
    return None  # no match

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


pdf_directory = "statements"
pdf_files = [f for f in os.listdir(pdf_directory) if f.endswith(".pdf")]
#pdf_files = "statements/statement1224.pdf"
totalRows = 0

for pdf_file in pdf_files:
    print(pdf_file)
    full_path = os.path.join(pdf_directory, pdf_file)
    print(full_path)
    transactions, file_name = extract_transactions_from_pdf(full_path)
    df = pd.DataFrame(transactions, columns=["date", "description", "amount"])
    rowLen = len(df)
    print(f"Length of File: {len(df)}")
    print("_________DATA FOUND_________")
    print(file_name)
    df["label"] = pd.NA
    
    for idx, row in df.iterrows():
        rowLen = rowLen-1
        totalRows = totalRows + 1
        a = auto_label(row["description"])
        if a != None:
            if "PURCHASE BP" in row["description"] and row['amount'] > 15.0:
                a = "Fuel / Gas"
            if "KWIK TRIP" in row["description"] and row['amount'] > 15.0:
                a = "Fuel / Gas"
            df.at[idx, "category"] = a
            continue
        print()
        print(f"[{idx}] {row['date']}  |  {row['description']}  |  {row['amount']:>8.2f}")
        print(f"Rows left: {rowLen}")
        print()
        while True:
            try:
                code = int(input("Enter label code: "))
                if code not in CODES:
                    raise ValueError
                break
            except ValueError:
                print(" Invalid code. Try again.")

        # Apply choice
        if code != 0:            # 0 = leave blank
            df.at[idx, "category"] = CODES[code]
    #move pdf to processed dir
    dest = PROCESSED_DIR / pdf_file
    shutil.move(full_path, dest)
    
    #convert pd to parquet
    parquet_name = file_name + ".parquet"
    parquet_path = DATA_DIR / parquet_name
    df.to_parquet(parquet_path, index=False)
    print(f"File Processed, {totalRows} added so far")
    
    

