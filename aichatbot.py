import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import matplotlib.pyplot as plt

# Load datasets
train_data = pd.read_csv('Training.csv')
test_data = pd.read_csv('Testing.csv')

# Extract features and labels
feature_cols = train_data.columns[:-1]
X = train_data[feature_cols]
y = train_data['prognosis']

# Encode disease labels as integers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split data for training and validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.33, random_state=42)

# Prepare test data similarly
X_test = test_data[feature_cols]
y_test = label_encoder.transform(test_data['prognosis'])

# Greeting phrases for initial interaction
GREETING_INPUTS = ("hello", "hi", "hey", "greetings", "what's up", "good morning", "good evening")
GREETING_RESPONSES = ["Hi there!", "Hello!", "Greetings!", "Hey! How can I assist you today?"]

# Train the decision tree classifier
decision_tree = DecisionTreeClassifier()
decision_tree.fit(X_train, y_train)

# Function to detect greetings from user input
def detect_greeting(sentence):
    for word in sentence.lower().split():
        if word in GREETING_INPUTS:
            return random.choice(GREETING_RESPONSES)

# Function to decode prediction to disease name
def decode_disease(node_values):
    node = node_values[0]
    disease_indices = node.nonzero()
    diseases = label_encoder.inverse_transform(disease_indices[0])
    return diseases

# Recursive function to navigate decision tree based on user symptoms
def traverse_tree(tree, features):
    tree_ = tree.tree_
    feature_names = [
        features[i] if i != _tree.TREE_UNDEFINED else "undefined"
        for i in tree_.feature
    ]
    
    reported_symptoms = []
    
    def walk(node, depth=0):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            symptom = feature_names[node]
            threshold = tree_.threshold[node]
            
            print(f"HealthBot: Do you experience '{symptom}'? (yes/no)")
            response = input().strip().lower()
            
            if response == 'yes':
                value = 1
            elif response == 'no':
                value = 0
            else:
                print("HealthBot: Sorry, I didn't understand that. Please answer 'yes' or 'no'.")
                value = 0
            
            if value <= threshold:
                walk(tree_.children_left[node], depth + 1)
            else:
                reported_symptoms.append(symptom)
                walk(tree_.children_right[node], depth + 1)
        else:
            possible_diseases = decode_disease(tree_.value[node])
            diagnosis = possible_diseases[0]
            print(f"HealthBot: Based on your symptoms, you might have {diagnosis}.")
            
            # Show other symptoms often associated with this disease
            related_symptoms = train_data.columns[(train_data.loc[train_data['prognosis'] == diagnosis].iloc[:, :-1].values[0] == 1)]
            print(f"HealthBot: Common symptoms of {diagnosis} include:")
            for i, symptom in enumerate(related_symptoms, 1):
                print(f"  {i}. {symptom}")
            
            # Provide doctor consultation advice based on risk
            import csv
            with open('doc_consult.csv', 'r') as f:
                reader = csv.reader(f)
                consult_risk = {row[0]: int(row[1]) for row in reader}
            
            risk_level = consult_risk.get(diagnosis, 0)
            if risk_level > 50:
                print("HealthBot: It's highly recommended to consult a doctor promptly.")
            else:
                print("HealthBot: You may consider consulting a doctor if symptoms persist.")
            
            # Visualize risk with a bar chart
            labels = ['Consult Doctor', 'No Immediate Consultation']
            values = [risk_level, 100 - risk_level]
            plt.bar(labels, values, color=['red', 'green'])
            plt.ylim(0, 100)
            plt.ylabel('Risk Percentage')
            plt.title('Doctor Consultation Recommendation')
            plt.show()

    walk(0)

def main():
    print("HealthBot: Hi! I am HealthBot, your virtual health assistant. Type any greeting (ex. Hello) to start! Type 'exit' anytime to quit.")
    while True:
        user_input = input("You: ").lower()
        if user_input in ['exit', 'quit', 'bye']:
            print("HealthBot: Take care! Goodbye!")
            break
        elif detect_greeting(user_input):
            print("HealthBot:", detect_greeting(user_input))
            print("HealthBot: Please respond with 'yes' or 'no' to the following questions about your symptoms.")
            traverse_tree(decision_tree, feature_cols)
        else:
            print("HealthBot: Sorry, I can only respond to greetings or help diagnose symptoms. Please say 'hello' to start.")

if __name__ == "__main__":
    main()
