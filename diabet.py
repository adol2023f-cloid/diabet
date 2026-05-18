import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# CSV faylını DataFrame kimi yükləmək
df = pd.read_csv('diabetes.csv')

# İçində 0 olan və düzəldiləcək sütunların siyahısı
list = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# 0 dəyərlərini həmin sütunun median qiyməti ilə əvəz etmək
for i in list:
    df[i] = df[i].replace(0, df[i].median())

# Giriş məlumatlarını seçmək
x = df.drop('Outcome', axis=1)

# Çıxış nəticələrini seçmək
y = df['Outcome']

# Dataseti train və test hissələrinə ayırmaq
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Logistic Regression modelini yaratmaq
lr = LogisticRegression()

# Modeli train məlumatları üzərində öyrətmək
model = lr.fit(x_train, y_train)

# Öyrədilmiş modeli model.pkl faylı kimi yadda saxlamaq
pickle.dump(model, open('model.pkl', 'wb'))