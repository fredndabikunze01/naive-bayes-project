
# ============================================================
# PROJECT: EMAIL SPAM DETECTION USING NAIVE BAYES CLASSIFIER
# ALGORITHM: MULTINOMIAL NAIVE BAYES
# LANGUAGE: PYTHON
# ============================================================

# STEP 1: IMPORT REQUIRED LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ============================================================
# STEP 2: PREPARE THE DATASET
# ============================================================

spam_messages = [
    "Congratulations you have won a free prize",
    "Claim your free cash reward today",
    "You are selected for a lottery prize",
    "Click here to receive your free gift",
    "Urgent claim your money now",
    "Win a new smartphone today",
    "You have won a free vacation",
    "Get your exclusive cash bonus",
    "Limited offer claim your reward",
    "Congratulations you are a lucky winner",
    "Free entry into our prize competition",
    "Receive cash rewards immediately",
    "You won a lottery claim now",
    "Claim your free shopping voucher",
    "Get a free gift by clicking here",
    "Special offer win money today",
    "Your cash prize is waiting",
    "Congratulations claim your bonus",
    "Win exciting prizes with this offer",
    "Get free money now",
    "You have been selected to win cash",
    "Claim your reward before it expires",
    "Exclusive offer for lucky winners",
    "Free smartphone offer available now",
    "Urgent you won a cash prize",
    "Click to claim your lottery reward",
    "Get your free prize today",
    "Congratulations your gift is ready",
    "Win big with our special promotion",
    "Claim your money reward immediately",
    "You are our lucky competition winner",
    "Free bonus available for you",
    "Receive your prize by clicking here",
    "Special lottery offer claim today",
    "You won a free shopping reward",
    "Get cash bonus from this promotion",
    "Your free gift is waiting for you",
    "Act now to claim your prize",
    "Win free tickets in our competition",
    "Claim your exclusive money reward",
    "Congratulations your prize is confirmed",
    "Get a free bonus today",
    "You have won exciting cash rewards",
    "Click here for a special prize",
    "Limited time free money offer",
    "Your lottery reward is ready",
    "Claim your free voucher now",
    "Win a smartphone in our competition",
    "Get your cash prize immediately",
    "Congratulations receive your free gift"
]

normal_messages = [
    "Please send me the project report",
    "Are we meeting at school tomorrow",
    "The teacher is in the classroom",
    "I will call you later today",
    "Please check the document I sent",
    "The meeting starts at nine tomorrow",
    "Can you help me with my assignment",
    "We have a lecture this afternoon",
    "Please submit your work before Friday",
    "I am going to the office today",
    "Thank you for your assistance",
    "The project presentation is tomorrow",
    "Please send the meeting notes",
    "I will arrive at school early",
    "Can we discuss the project today",
    "The report is ready for review",
    "Please call me when you are available",
    "I have completed my assignment",
    "We are having a group discussion",
    "The class starts at eight o'clock",
    "Please share the lecture materials",
    "I will see you at the library",
    "The office is closed today",
    "Can you send me the project file",
    "We need to prepare for our presentation",
    "I have received your email",
    "Please review the attached report",
    "The examination begins next week",
    "I am working on the database project",
    "Let us meet after the lecture",
    "The school timetable has been updated",
    "Please remember our meeting tomorrow",
    "I will send the information this evening",
    "Our group project is progressing well",
    "Can you explain this topic to me",
    "The computer laboratory is open",
    "I have finished reading the document",
    "Please check your class schedule",
    "We will discuss the results tomorrow",
    "Thank you for sharing the information",
    "The lecturer has provided new instructions",
    "I am preparing my presentation slides",
    "Please bring your notebook to class",
    "The assignment deadline is Friday",
    "We have a practical session tomorrow",
    "I will visit the library this afternoon",
    "Please confirm the meeting time",
    "The system is working correctly",
    "Can you help me test the application",
    "I will send the final report tomorrow"
]


# Combine messages and labels

data = {
    "message": spam_messages + normal_messages,
    "label": (
        ["spam"] * len(spam_messages)
        + ["not spam"] * len(normal_messages)
    )
}

df = pd.DataFrame(data)


# ============================================================
# STEP 3: DISPLAY DATASET INFORMATION
# ============================================================

print("\n========== DATASET INFORMATION ==========")

print(df.head(10))

print("\nTotal messages:", len(df))

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# STEP 4: PREPARE FEATURES AND TARGET
# ============================================================

X = df["message"]
y = df["label"]


# ============================================================
# STEP 5: SPLIT DATA INTO TRAINING AND TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))


# ============================================================
# STEP 6: CREATE THE NAIVE BAYES PIPELINE
# ============================================================

model = Pipeline([
    (
        "vectorizer",
        CountVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=0.5)
    )
])


# ============================================================
# STEP 7: TRAIN THE MODEL
# ============================================================

print("\n========== MODEL TRAINING ==========")

model.fit(X_train, y_train)

print("Model trained successfully!")


# ============================================================
# STEP 8: MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# STEP 9: EVALUATE MODEL PERFORMANCE
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam",
    zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")


# ============================================================
# STEP 10: CLASSIFICATION REPORT
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# STEP 11: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["not spam", "spam"]
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Spam", "Spam"]
)

disp.plot(cmap="Blues")

plt.title("Naive Bayes Email Spam Detection")
plt.tight_layout()

plt.show()


# ============================================================
# STEP 12: CROSS-VALIDATION
# ============================================================

print("\n========== 5-FOLD CROSS-VALIDATION ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("Individual fold accuracies:")

for i, score in enumerate(cv_scores, start=1):
    print(f"Fold {i}: {score * 100:.2f}%")

print(
    f"Average cross-validation accuracy: "
    f"{cv_scores.mean() * 100:.2f}%"
)


# ============================================================
# STEP 13: TEST THE MODEL WITH NEW MESSAGES
# ============================================================

print("\n========== NEW MESSAGE PREDICTIONS ==========")

new_messages = [
    "Congratulations you won a free cash prize",
    "Please send me the project report",
    "Claim your free smartphone reward now",
    "We have a meeting at school tomorrow",
    "Click here to receive your lottery reward",
    "Can you help me with my assignment"
]

predictions = model.predict(new_messages)

probabilities = model.predict_proba(new_messages)

for message, prediction, probability in zip(
    new_messages,
    predictions,
    probabilities
):

    print("\nMessage:", message)
    print("Prediction:", prediction)

    print(
        "Prediction confidence:",
        f"{max(probability) * 100:.2f}%"
    )


# ============================================================
# STEP 14: SAVE DATASET
# ============================================================

df.to_csv(
    "spam_detection_dataset.csv",
    index=False
)

print("\nDataset saved as spam_detection_dataset.csv")


# ============================================================
# STEP 15: FINAL PROJECT SUMMARY
# ============================================================

print("\n========== PROJECT SUMMARY ==========")

print("Project: Email Spam Detection")
print("Algorithm: Multinomial Naive Bayes")
print("Total messages:", len(df))
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))
print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Cross-validation accuracy: {cv_scores.mean() * 100:.2f}%")

print("\nProject execution completed successfully!")
