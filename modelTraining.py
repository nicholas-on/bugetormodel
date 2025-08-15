import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score,f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight 
#from transformers import BertTokenizer, BertModel
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import time
from sentence_transformers import SentenceTransformer
import joblib

'''current best model
Accuracy:  0.7820
Precision: 0.8361
Recall:    0.7820
F1 Score:  0.7833
'''
# tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
# bert_model = BertModel.from_pretrained("bert-base-uncased")
# bert_model.eval()

def fit_scaler_on_train(train_file):
    df = pd.read_parquet(train_file, columns=["amount", "label"])
    scaler = StandardScaler()
    scaler.fit(df[["amount"]])
    joblib.dump(scaler, "scaler.pkl")
    label_encoder = LabelEncoder()
    label_encoder.fit(df["label"])
    joblib.dump(label_encoder, "label_encoder.pkl")
    return scaler, label_encoder
  
#about 25 rows per second, Accuracy:  0.1220
def get_bert_embedding(text):
    with torch.no_grad():
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=16)
        outputs = bert_model(**inputs)
        # Mean pooling (ignore padding)
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state.squeeze(0)  # shape: [seq_len, hidden]
        input_mask_expanded = attention_mask.squeeze(0).unsqueeze(-1).expand(token_embeddings.size())
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=0)
        sum_mask = input_mask_expanded.sum(dim=0)
        mean_embedding = sum_embeddings / torch.clamp(sum_mask, min=1e-9)
        return mean_embedding

def setupDataset(file_name, sentence_model, scaler, label_encoder):
  #normalize numeric features (skip date)
  df = pd.read_parquet(file_name, columns=["description", "amount", "label"])
  print(f"file: {file_name} rows: {len(df)}")
  df[["amount_norm"]] = scaler.transform(df[["amount"]])
  amounts = torch.tensor(df["amount_norm"].values, dtype=torch.float32).unsqueeze(1)
  
  #BERT embeddings
  #desc_embeddings = torch.stack([get_bert_embedding(desc) for desc in df["description"]])
  
  #sentence_transform embeddings
  desc_embeddings = sentence_model.encode(df["description"].tolist(), convert_to_tensor=True, batch_size=64)
  
  #Turn labels from string to numeric, Save these for decoding later
  df["label_idx"] = label_encoder.transform(df["label"])
  label_to_idx = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
  idx_to_label = {v: k for k, v in label_to_idx.items()}
  labels = torch.tensor(df["label_idx"].values, dtype=torch.long)
  
  inputs = torch.cat([desc_embeddings, amounts], dim=1)
  dataset = TransactionDataset(inputs, labels)
  #return complete dataset and idx_to_label dictionairy for later conversion, should only need one, maybe could do it before the function
  return dataset, idx_to_label

#setup dataset in a class
class TransactionDataset(Dataset):
  #takes in directory where data is
  def __init__(self, inputs, labels):
    self.X = inputs
    self.y = labels
  #should this return len x?
  def __len__(self):
    return len(self.y)
  #takes in location, returns one item and its label
  def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

#create model class
class TextClassifier(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
          nn.Linear(embedding_dim, 256),
          nn.ReLU(),
          nn.Dropout(0.4),
          nn.Linear(256, 128),
          nn.ReLU(),
          nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

#**************TRAINING***************
def train_model(train_file, val_file, test_file):
  sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
  scaler, label_encoder = fit_scaler_on_train(train_file)
  start_time = time.time()
  # Training parameters
  #embedding_dim = 769 # for BERT
  embedding_dim = 385 #for sentence-transformer, desc_embedding is 364 + 1 for amount
  hidden_dim = 128
  num_classes = 8
  batch_size = 32
  num_epochs = 12
  learning_rate = 0.001

  # Create the model

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  model = TextClassifier(embedding_dim, hidden_dim, num_classes)
  model.to(device)

  # Define the loss function and optimizer
  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

  #############
  end_time2 = time.time()
  elapsed_time = end_time2 - start_time

  print(f"Elapsed time to create model: {elapsed_time:.4f} seconds")
  #############

  # Create data loaders for the training and validation sets
  train_dataset, train_dict = setupDataset(train_file, sentence_model, scaler, label_encoder)

  #############
  end_time3 = time.time()
  elapsed_time = end_time3 - end_time2

  print(f"Elapsed time to load train dataset with embeddings: {elapsed_time:.4f} seconds")
  #############

  valid_dataset, valid_dict = setupDataset(val_file, sentence_model, scaler, label_encoder)
  #############
  end_time4 = time.time()
  elapsed_time = end_time4 - end_time3

  print(f"Elapsed time to load val dataset with embeddings: {elapsed_time:.4f} seconds")
  #############

  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)


  # Iterate over the training data for the specified number of epochs
  best_val_acc = 0.0
  for epoch in range(num_epochs):
      model.train()
      running_loss = 0.0
      for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        #print("Sample logits:", outputs[:2])
        #print("Sample predictions:", torch.argmax(outputs, dim=1)[:10])
        #print("Ground truth:", y_batch[:10])
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

      # Evaluate on the validation set after every epoch
      model.eval()
      correct, total = 0, 0
      with torch.no_grad():
          for X_val, y_val in valid_loader:
              X_val, y_val = X_val.to(device), y_val.to(device)
              preds = torch.argmax(model(X_val), dim=1)
              correct += (preds == y_val).sum().item()
              total += y_val.size(0)
              

              # Inside training loop:
              if correct / total > best_val_acc:
                  best_val_acc = correct / total
                  torch.save(model.state_dict(), "best_model1.pt")

      print(f"Epoch {epoch+1} | Train Loss: {running_loss/len(train_loader):.4f} | Val Acc: {correct/total:.2%}")
      
      
  #*********************TEST Model
      # Load the test set or a separate evaluation set
      
  #############
  end_time5 = time.time()
  elapsed_time = end_time5 - end_time4

  print(f"Elapsed time to train: {elapsed_time:.4f} seconds")
  #############

  test_dataset, test_dict = setupDataset(test_file, sentence_model, scaler, label_encoder)
  test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

  # Use the trained model to make predictions on the test set
  model.eval()
  predicted_labels_list = []
  targets_list = []

  with torch.no_grad():
      for inputs, targets in test_loader:
          inputs = inputs.float()  # ensure float32, if using BERT embeddings + numbers
          outputs = model(inputs)

          predicted_indices = torch.argmax(outputs, dim=1)
          predicted_labels_list.extend(predicted_indices.tolist())
          targets_list.extend(targets.tolist())

  # Convert predicted indices back to string labels (optional)
  decoded_preds = [test_dict[i] for i in predicted_labels_list]
  decoded_targets = [test_dict[i] for i in targets_list]

  # Compute metrics
  accuracy = accuracy_score(targets_list, predicted_labels_list)
  precision = precision_score(targets_list, predicted_labels_list, average='weighted', zero_division=0)
  recall = recall_score(targets_list, predicted_labels_list, average='weighted')
  f1 = f1_score(targets_list, predicted_labels_list, average='weighted')

  print(f"Accuracy:  {accuracy:.4f}")
  print(f"Precision: {precision:.4f}")
  print(f"Recall:    {recall:.4f}")
  print(f"F1 Score:  {f1:.4f}")
  print(classification_report(targets_list, predicted_labels_list, target_names=test_dict.values()))

  #############
  end_time6 = time.time()
  elapsed_time = end_time6 - end_time5

  print(f"Elapsed time to finish testing: {elapsed_time:.4f} seconds")
  #############

if __name__ == "__main__":
  train_file = 'train.parquet'
  val_file = 'val.parquet'
  #test_file = 'test.parquet'
  test_file = 'unseen_vendor_test2.parquet'
  train_model(train_file, val_file, test_file)