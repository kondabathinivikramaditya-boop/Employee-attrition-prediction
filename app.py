import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve

st.set_page_config(page_title='Employee Attrition Predict', page_icon='◈', layout='wide')
st.markdown('''<style>
.stApp {background:radial-gradient(ellipse at 85% 0%,#25204b 0%,#0b1020 42%,#080c17 100%);color:#edf2ff}
[data-testid="stSidebar"] {background:#101629;border-right:1px solid #29334f}
.block-container {padding-top:2rem;max-width:1500px}
[data-testid="stMetric"] {background:linear-gradient(135deg,#19223b,#11182b);border:1px solid #354366;border-radius:18px;padding:20px;box-shadow:0 8px 28px #0004}
[data-testid="stMetricValue"] {color:#67e8f9;font-weight:750}
[data-testid="stMetricLabel"] {color:#b7c4e2}
.stButton button,.stDownloadButton button {background:linear-gradient(100deg,#7950e8,#087eae);color:white;border:0;border-radius:12px;font-weight:700}
.hero {padding:30px;border:1px solid #514481;border-radius:24px;background:linear-gradient(115deg,#211b43,#132b40);margin-bottom:24px}
.hero h1 {font-size:3rem;margin:8px 0;color:#f5f4ff;letter-spacing:-2px}.hero p {color:#b8c8e7;margin:0}.eyebrow {color:#67e8f9;font-size:12px;letter-spacing:3px;font-weight:800}
</style>''',unsafe_allow_html=True)
COLORS=['#22d3ee','#a78bfa','#fb7185','#34d399','#fbbf24']
DROP=['EmployeeCount','EmployeeNumber','Over18','StandardHours']
# Exclude personal demographic fields from prediction; retain for neither scoring nor ranking.
EXCLUDE=DROP+['Age','Gender','MaritalStatus']

def chart(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(color='#dce6ff'),margin=dict(l=20,r=20,t=55,b=25),legend=dict(orientation='h',y=-.18),colorway=COLORS)
    st.plotly_chart(fig,use_container_width=True)

@st.cache_data
def load(raw):
    return pd.read_csv(io.BytesIO(raw))

@st.cache_resource
def train(raw):
    df=load(raw).drop_duplicates().copy()
    df.columns=df.columns.str.strip().str.lstrip('\ufeff')
    if 'Attrition' not in df: raise ValueError('CSV must contain an Attrition column.')
    target=df['Attrition'].astype(str).str.strip().str.lower().map({'yes':1,'no':0,'1':1,'0':0})
    if target.isna().any() or target.nunique()!=2: raise ValueError('Attrition must contain both Yes and No (or 1 and 0).')
    X=df.drop(columns=['Attrition']+EXCLUDE,errors='ignore')
    # Only use known HR dataset fields, avoiding accidental identifiers or leakage.
    allowed=['BusinessTravel','DailyRate','Department','DistanceFromHome','Education','EducationField','EnvironmentSatisfaction','HourlyRate','JobInvolvement','JobLevel','JobRole','JobSatisfaction','MonthlyIncome','MonthlyRate','NumCompaniesWorked','OverTime','PercentSalaryHike','PerformanceRating','RelationshipSatisfaction','StockOptionLevel','TotalWorkingYears','TrainingTimesLastYear','WorkLifeBalance','YearsAtCompany','YearsInCurrentRole','YearsSinceLastPromotion','YearsWithCurrManager']
    X=X[[c for c in allowed if c in X]].copy()
    X=X.dropna(axis=1,how='all')
    if X.empty: raise ValueError('No supported HR features found.')
    if target.value_counts().min()<5 or len(target)<10: raise ValueError('At least five records per attrition class are required.')
    if X.isna().any().any(): raise ValueError('Please remove or fill missing feature values in the CSV before training.')
    cat=X.select_dtypes(exclude='number').columns.tolist(); num=X.select_dtypes(include='number').columns.tolist()
    pre=ColumnTransformer([('numeric',StandardScaler(),num),('category',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),cat)])
    pipe=Pipeline([('preprocess',pre),('scale',StandardScaler()),('model',LogisticRegression(random_state=42,max_iter=2000))])
    a,b,c,d=train_test_split(X,target,test_size=.2,random_state=42,stratify=target)
    pipe.fit(a,c); prob=pipe.predict_proba(b)[:,1]; pred=pipe.predict(b)
    return df.assign(Attrition=target.map({0:'No',1:'Yes'})),X,pipe,d,pred,prob,pipe.score(a,c)

st.sidebar.markdown('## EMPLOYEE ATTRITION PREDICT\nWorkforce intelligence / ML lab')
page=st.sidebar.radio('WORKSPACE',['Overview','Scenario simulator','Model diagnostics','Methodology'])
file=st.sidebar.file_uploader('Upload HR dataset',type=['csv'])
root=Path(__file__).resolve().parent
local=next((p for p in sorted(root.rglob('*.csv')) if p.name.lower() in {'hr-employee-attrition.csv','wa_fn-usec_-hr-employee-attrition.csv'}),root/'HR-Employee-Attrition.csv')
raw=file.getvalue() if file is not None else local.read_bytes() if local.exists() else None
st.sidebar.caption('Logistic regression · Research prototype · v1.0')
st.markdown('<div class="hero"><div class="eyebrow">PEOPLE ANALYTICS / MACHINE LEARNING</div><h1>Employee Attrition <span style="color:#67e8f9">Predict</span></h1><p>Understand workforce trends. Explore retention signals. Evaluate predictive models.</p></div>',unsafe_allow_html=True)
if raw is None:
    st.info('Upload HR-Employee-Attrition.csv in the sidebar, or place it beside app.py in your GitHub repository.')
    st.subheader('Notebook benchmark · historical results')
    a,b=st.columns(2);a.metric('Training accuracy','89.11%');b.metric('Testing accuracy','87.76%')
    st.caption('Reported by the supplied notebook; not live results. The deployed pipeline uses a revised feature set and stratified split.')
    st.markdown('### Explore the platform\n**Overview** — interactive workforce analytics  ·  **Scenario simulator** — hypothetical profiles  ·  **Model diagnostics** — held-out evaluation')
    st.stop()
try:
    df,X,model,y,pred,prob,train_acc=train(raw)
except Exception as e:
    st.error(f'Unable to train: {e}');st.stop()
st.sidebar.success(f'Dataset ready · {len(df):,} records')
if page=='Overview':
    st.subheader('Workforce overview')
    view=df
    if 'Department' in df:
        departments=sorted(df.Department.dropna().unique().tolist()); selected=st.multiselect('Filter departments',departments,default=departments)
        view=df[df.Department.isin(selected)]
    if view.empty: st.warning('Select at least one department.');st.stop()
    left=int(view.Attrition.eq('Yes').sum()); a,b,c,d=st.columns(4)
    a.metric('Employees',f'{len(view):,}');b.metric('Attrition rate',f'{left/len(view):.1%}');c.metric('Departures',f'{left:,}');d.metric('Retention rate',f'{1-left/len(view):.1%}')
    a,b=st.columns(2)
    with a: chart(px.pie(view,names='Attrition',hole=.72,title='Workforce composition',color='Attrition',color_discrete_map={'No':COLORS[0],'Yes':COLORS[2]}))
    with b:
        group='Department' if 'Department' in view else 'Attrition'
        rates=view.assign(Departure=view.Attrition.eq('Yes').astype(int)).groupby(group).Departure.mean().mul(100).reset_index()
        chart(px.bar(rates,x=group,y='Departure',color=group,title='Observed attrition rate (%)',color_discrete_sequence=COLORS))
    a,b=st.columns(2)
    with a:
        if 'MonthlyIncome' in view: chart(px.box(view,x='Attrition',y='MonthlyIncome',color='Attrition',title='Monthly income distribution',color_discrete_sequence=COLORS))
    with b:
        if 'OverTime' in view: chart(px.histogram(view,x='OverTime',color='Attrition',barmode='group',title='Overtime and observed departures',color_discrete_sequence=COLORS))
    st.caption('Observed associations are not causal effects. Department filters affect this overview only.')
    st.download_button('Export aggregate attrition summary',rates.to_csv(index=False),'attrition_summary.csv','text/csv')
elif page=='Scenario simulator':
    st.subheader('Hypothetical employee scenario')
    st.info('Educational simulation only. Do not use scores to make decisions about individual employees, hiring, promotion or termination.')
    with st.form('scenario'):
        values={}; cols=st.columns(3)
        for i,col in enumerate(X.columns):
            with cols[i%3]:
                s=X[col]; label=''.join((' '+ch if ch.isupper() and j else ch) for j,ch in enumerate(col))
                if pd.api.types.is_numeric_dtype(s):
                    if s.nunique()<=10 or s.min()==s.max(): values[col]=st.selectbox(label,sorted(s.unique().tolist()),index=sorted(s.unique().tolist()).index(s.mode().iloc[0]))
                    else: values[col]=st.number_input(label,min_value=float(s.min()),max_value=float(s.max()),value=float(s.median()))
                else: values[col]=st.selectbox(label,sorted(s.unique().tolist()))
        submit=st.form_submit_button('Run scenario analysis',use_container_width=True)
    if submit:
        p=float(model.predict_proba(pd.DataFrame([values],columns=X.columns))[0,1]);a,b=st.columns([1,1])
        with a:
            fig=go.Figure(go.Indicator(mode='gauge+number',value=p*100,number={'suffix':'%'},title={'text':'Estimated attrition probability'},gauge={'axis':{'range':[0,100]},'bar':{'color':'#a78bfa'},'steps':[{'range':[0,100],'color':'#25304a'}]}));chart(fig)
        with b:
            st.metric('Estimated probability',f'{p:.1%}');st.write('This is a model estimate for a hypothetical profile, not a certainty or a recommendation. Probability calibration has not been validated.')
elif page=='Model diagnostics':
    st.subheader('Model performance · held-out test set')
    metrics=[('Accuracy',accuracy_score(y,pred)),('Precision',precision_score(y,pred,zero_division=0)),('Recall',recall_score(y,pred,zero_division=0)),('F1 score',f1_score(y,pred,zero_division=0)),('ROC AUC',roc_auc_score(y,prob))]
    for col,(name,val) in zip(st.columns(5),metrics): col.metric(name,f'{val:.1%}')
    a,b=st.columns(2)
    with a: chart(px.imshow(confusion_matrix(y,pred,labels=[0,1]),x=['Stay','Leave'],y=['Stay','Leave'],text_auto=True,color_continuous_scale=['#151d35','#7950e8','#22d3ee'],labels={'x':'Predicted','y':'Actual'},title='Confusion matrix'))
    with b:
        fpr,tpr,_=roc_curve(y,prob);fig=px.area(x=fpr,y=tpr,title='ROC curve',labels={'x':'False positive rate','y':'True positive rate'});fig.add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line=dict(dash='dash',color='#94a3b8'));chart(fig)
    names=model.named_steps['preprocess'].get_feature_names_out(); coef=model.named_steps['model'].coef_[0]
    imp=pd.DataFrame({'Feature':[n.split('__',1)[-1] for n in names],'Coefficient':coef});imp['Magnitude']=imp.Coefficient.abs();imp=imp.nlargest(15,'Magnitude').sort_values('Coefficient');imp['Direction']=np.where(imp.Coefficient>0,'Positive','Negative')
    chart(px.bar(imp,x='Coefficient',y='Feature',color='Direction',orientation='h',title='Top 15 standardized model coefficients',color_discrete_map={'Positive':'#fb7185','Negative':'#22d3ee'},height=550))
    st.caption(f'Training accuracy: {train_acc:.2%} · Test records: {len(y)} · Threshold: 0.5. Coefficients are associations, not causal explanations.')
else:
    st.subheader('Behind the intelligence')
    st.markdown('''**01 / Data validation** — remove duplicate rows and validate target and features.\n\n**02 / Preprocessing** — one-hot encoding and standardization fitted only on training data.\n\n**03 / Training** — stratified 80/20 split, Logistic Regression, random seed 42.\n\n**04 / Evaluation** — accuracy, precision, recall, F1, ROC AUC and confusion matrix.\n\n**05 / Responsible use** — age, gender and marital status are excluded from prediction; remaining variables may still encode bias. No fairness or external validation has been performed. This is an educational prototype, not an employment decision system.''')
    st.write('Model features:',', '.join(X.columns))
    st.caption('The original notebook reported 89.11% training and 87.76% testing accuracy. Live metrics may differ because this application revises preprocessing and feature selection.')
st.divider();st.caption('EMPLOYEE ATTRITION PREDICT  /  Workforce intelligence research prototype  ·  Built with Streamlit, Plotly and scikit-learn')
