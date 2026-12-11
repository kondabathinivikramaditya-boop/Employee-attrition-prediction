from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title='Employee Attrition Predict', page_icon='📊', layout='wide')
st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at top right,#292052,#0b1020 60%); color:#f1f5ff;}
[data-testid="stMetric"] {background:#19233b;border:1px solid #39466b;border-radius:16px;padding:18px;}
[data-testid="stMetricValue"] {color:#67e8f9;}
[data-testid="stHeader"] {background:transparent;}
.stButton button {background:linear-gradient(90deg,#7848ed,#087fa5);color:white;border:0;border-radius:12px;}
</style>''', unsafe_allow_html=True)
st.title('Employee Attrition Predict')
st.caption('Workforce analytics • Logistic Regression • Educational ML prototype')

# Only six inputs are used for both training and prediction.
NUM = ['MonthlyIncome', 'YearsAtCompany', 'DistanceFromHome', 'JobSatisfaction', 'WorkLifeBalance']
CAT = ['OverTime']
FEATURES = NUM + CAT

@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip().str.lstrip('\ufeff')
    missing = set(FEATURES + ['Attrition']) - set(df.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    df['Attrition'] = df['Attrition'].astype(str).str.strip().str.lower().map({'yes': 1, 'no': 0, '1': 1, '0': 0})
    df['OverTime'] = df['OverTime'].astype(str).str.strip().str.lower().map({'yes': 'Yes', 'no': 'No'})
    for col in NUM:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=FEATURES + ['Attrition']).copy()
    if len(df) < 10 or df['Attrition'].value_counts().reindex([0,1], fill_value=0).min() < 5:
        raise ValueError('Dataset needs at least five valid records in each attrition class.')
    return df

@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df['Attrition'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    preprocess = ColumnTransformer([('numbers', StandardScaler(), NUM), ('category', OneHotEncoder(handle_unknown='ignore'), CAT)])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    return model, model.score(X_test, y_test)

root = Path(__file__).resolve().parent
files = sorted(root.rglob('*.csv'))
local = next((p for p in files if 'attrition' in p.name.lower()), None)
if local is None and len(files) == 1:
    local = files[0]
with st.sidebar:
    st.header('Workspace')
    page = st.radio('Navigation', ['Dashboard', 'Predict Attrition'])
    upload = st.file_uploader('Upload dataset (optional)', type='csv')
if upload is None and local is None:
    st.info('Upload the employee attrition CSV or add it to your GitHub repository.')
    st.stop()
try:
    df = load_data(upload if upload is not None else local)
    model, accuracy = train_model(df)
except Exception as error:
    st.error(str(error))
    st.stop()
st.sidebar.success(f'{len(df):,} employee records loaded')

if page == 'Dashboard':
    a, b, c, d = st.columns(4)
    a.metric('Employees', f'{len(df):,}')
    b.metric('Employees left', int(df.Attrition.sum()))
    c.metric('Attrition rate', f'{df.Attrition.mean():.1%}')
    d.metric('Test accuracy', f'{accuracy:.1%}')
    view = df.assign(Status=df.Attrition.map({0:'Stayed', 1:'Left'}))
    left, right = st.columns(2)
    with left:
        fig = px.pie(view, names='Status', hole=0.65, title='Employee retention', color='Status', color_discrete_map={'Stayed':'#22d3ee','Left':'#fb7185'})
        st.plotly_chart(fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)
    with right:
        rates = df.groupby('OverTime')['Attrition'].mean().mul(100).reset_index(name='Attrition rate (%)')
        fig = px.bar(rates, x='OverTime', y='Attrition rate (%)', color='OverTime', title='Attrition by overtime', color_discrete_sequence=['#a78bfa','#fb7185'])
        st.plotly_chart(fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)
    st.caption('Accuracy is measured on a held-out 20% test set. Charts show historical associations, not causal effects.')
else:
    st.subheader('Predict employee attrition')
    st.caption('Enter a hypothetical employee profile. Educational use only; not for individual employment decisions.')
    with st.form('prediction'):
        a,b = st.columns(2)
        with a:
            income = st.number_input('Monthly income', min_value=0, value=max(0,int(df.MonthlyIncome.median())), step=100)
            years = st.number_input('Years at company', min_value=0, value=max(0,int(df.YearsAtCompany.median())), step=1)
            distance = st.number_input('Distance from home', min_value=0, value=max(0,int(df.DistanceFromHome.median())), step=1)
        with b:
            satisfaction = st.select_slider('Job satisfaction (1 = low, 4 = high)', options=[1,2,3,4], value=3)
            balance = st.select_slider('Work-life balance (1 = poor, 4 = best)', options=[1,2,3,4], value=3)
            overtime = st.selectbox('Overtime', ['No','Yes'])
        submitted = st.form_submit_button('Predict Attrition', use_container_width=True)
    if submitted:
        profile = pd.DataFrame([[income,years,distance,satisfaction,balance,overtime]], columns=FEATURES)
        probability = model.predict_proba(profile)[0,1]
        st.metric('Estimated attrition probability', f'{probability:.1%}')
        st.progress(float(probability))
        if probability >= 0.5:
            st.warning('Model prediction: likely to leave')
        else:
            st.success('Model prediction: likely to stay')
        st.caption('Model classification uses a 50% threshold. Estimated probabilities are not guarantees.')
