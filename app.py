import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# --- Page Config ---
st.set_page_config(page_title="Adult Census Dashboard", page_icon="📊", layout="wide")

# --- Custom CSS for aesthetic improvements ---
# Following "Premium Designs" and "Rich Aesthetics" directives
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #fafafa;
    }
    h1, h2, h3 {
        color: #4db8ff;
        font-family: 'Inter', sans-serif;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1e2530;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #263345;
        color: #4db8ff;
        border-bottom: 2px solid #4db8ff;
    }
    .stat-box {
        background: linear-gradient(135deg, #1e2530 0%, #263345 100%);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        text-align: center;
        transition: transform 0.3s ease;
    }
    .stat-box:hover {
        transform: translateY(-5px);
    }
    .stat-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #4db8ff;
        margin: 10px 0;
    }
    .stat-label {
        font-size: 1rem;
        color: #a0aabf;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)


# --- Data Loading Function ---
@st.cache_data
def load_data():
    df = pd.read_csv("adult.csv")
    df.replace('?', np.nan, inplace=True)
    # create a clean income column for charts
    df['income_target'] = df['income'].apply(lambda x: '>50K' if '>50K' in str(x) else '<=50K')
    return df

@st.cache_resource
def load_model():
    model_path = "best_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

try:
    df = load_data()
except FileNotFoundError:
    st.error("Error: `adult.csv` not found. Please ensure the dataset is in the same directory.")
    st.stop()

model = load_model()

# --- App Header ---
st.markdown("<h1 style='text-align: center; margin-bottom: 2rem;'>💼 Adult Census Income Insights</h1>", unsafe_allow_html=True)

# --- Navigation ---
tab1, tab2, tab3 = st.tabs(["📈 Exploratory Data Analysis", "🎯 Predictive Modeling", "ℹ️ About Dataset"])

# ==========================================
# TAB 1: EDA
# ==========================================
with tab1:
    st.markdown("### Key Metrics Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Total Records</div>
            <div class="stat-value">{len(df):,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        perc_high = (df['income_target'] == '>50K').mean() * 100
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Earning >$50K</div>
            <div class="stat-value">{perc_high:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Avg Age</div>
            <div class="stat-value">{df['age'].mean():.0f} yrs</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Avg Hours/Week</div>
            <div class="stat-value">{df['hours.per.week'].mean():.1f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br><hr><br>", unsafe_allow_html=True)
    
    # Visualizations
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("#### Income Distribution by Age")
        fig1 = px.histogram(df, x="age", color="income_target", 
                           marginal="box",
                           color_discrete_sequence=["#ef553b", "#00cc96"],
                           opacity=0.8)
        fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#fafafa")
        st.plotly_chart(fig1, use_container_width=True)
        
    with col_chart2:
        st.markdown("#### Income by Education Level")
        edu_order = ['Preschool', '1st-4th', '5th-6th', '7th-8th', '9th', '10th', '11th', '12th', 'HS-grad', 'Some-college', 'Assoc-voc', 'Assoc-acdm', 'Bachelors', 'Masters', 'Prof-school', 'Doctorate']
        # Compute percentages
        edu_counts = df.groupby(['education', 'income_target']).size().unstack(fill_value=0)
        edu_perc = edu_counts.div(edu_counts.sum(axis=1), axis=0).reset_index()
        # Sort by actual education num to make sense visually, but since we grouped by we can just reindex
        if 'education.num' in df.columns:
            edu_map = df[['education', 'education.num']].drop_duplicates().set_index('education')['education.num']
            edu_perc['num'] = edu_perc['education'].map(edu_map)
            edu_perc = edu_perc.sort_values('num')
            
        fig2 = px.bar(edu_perc, x='education', y='>50K', 
                     color='>50K', color_continuous_scale="blues",
                     labels={'>50K': 'Probability of >$50K'})
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#fafafa", coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_chart3, col_chart4 = st.columns(2)
    
    with col_chart3:
        st.markdown("#### Workclass vs Income")
        fig3 = px.sunburst(df.dropna(subset=['workclass']), path=['income_target', 'workclass'], 
                           color='income_target', color_discrete_map={'>50K':'#00cc96', '<=50K':'#ef553b'})
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#fafafa")
        st.plotly_chart(fig3, use_container_width=True)
        
    with col_chart4:
        st.markdown("#### Gender Disparity in Income")
        fig4 = px.histogram(df, x="sex", color="income_target", barmode="group",
                            color_discrete_sequence=["#ef553b", "#00cc96"])
        fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#fafafa")
        st.plotly_chart(fig4, use_container_width=True)


# ==========================================
# TAB 2: Predictive Modeling
# ==========================================
with tab2:
    st.markdown("### Predict Income Class")
    st.write("Use the trained Machine Learning pipeline to predict if a hypothetical profile would earn over $50K a year.")
    
    if model is None:
        st.warning("Model not found. Please run `train_model.py` to generate `best_model.pkl`")
    else:
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.slider("Age", 17, 90, 35)
                workclass = st.selectbox("Workclass", df['workclass'].dropna().unique())
                education = st.selectbox("Education", df['education'].dropna().unique())
                marital_status = st.selectbox("Marital Status", df['marital.status'].dropna().unique())
                
            with col2:
                occupation = st.selectbox("Occupation", df['occupation'].dropna().unique())
                relationship = st.selectbox("Relationship", df['relationship'].dropna().unique())
                race = st.selectbox("Race", df['race'].dropna().unique())
                sex = st.selectbox("Sex", df['sex'].dropna().unique())
                
            with col3:
                capital_gain = st.number_input("Capital Gain", 0, 100000, 0)
                capital_loss = st.number_input("Capital Loss", 0, 5000, 0)
                hours_per_week = st.slider("Hours per Week", 1, 99, 40)
                native_country = st.selectbox("Native Country", df['native.country'].dropna().unique())
                
            # 'fnlwgt' and 'education.num' were used in training. Let's provide defaults for them based on simple logic or means.
            # actually our model uses all columns from original df, lets get the mean for fnlwgt
            fnlwgt = df['fnlwgt'].mean()
            # map education to education num
            edu_map = df[['education', 'education.num']].drop_duplicates().set_index('education').to_dict()['education.num']
            education_num = edu_map.get(education, 9)

            submitted = st.form_submit_button("Predict Income", use_container_width=True, type="primary")
            
            if submitted:
                # Create a dataframe for the single input
                input_data = pd.DataFrame([{
                    col: None for col in df.columns if col not in ['income', 'income_target']
                }])
                
                input_data.loc[0, 'age'] = age
                input_data.loc[0, 'workclass'] = workclass
                input_data.loc[0, 'fnlwgt'] = fnlwgt
                input_data.loc[0, 'education'] = education
                input_data.loc[0, 'education.num'] = education_num
                input_data.loc[0, 'marital.status'] = marital_status
                input_data.loc[0, 'occupation'] = occupation
                input_data.loc[0, 'relationship'] = relationship
                input_data.loc[0, 'race'] = race
                input_data.loc[0, 'sex'] = sex
                input_data.loc[0, 'capital.gain'] = capital_gain
                input_data.loc[0, 'capital.loss'] = capital_loss
                input_data.loc[0, 'hours.per.week'] = hours_per_week
                input_data.loc[0, 'native.country'] = native_country
                
                prediction = model.predict(input_data)[0]
                proba = model.predict_proba(input_data)[0]
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                if prediction == 1:
                    st.success(f"### 🎉 Prediction: >$50K (Probability: {proba[1]:.2%})")
                else:
                    st.error(f"### 📉 Prediction: <=$50K (Probability: {proba[0]:.2%})")

# ==========================================
# TAB 3: About
# ==========================================
with tab3:
    st.markdown("### Context")
    st.info("Extraction was done by Barry Becker from the 1994 Census database. A set of reasonably clean records was extracted using the following conditions: ((AAGE>16) && (AGI>100) && (AFNLWGT>1)&& (HRSWK>0))")
    
    st.markdown("### Raw Data Preview")
    st.dataframe(df.head(100), use_container_width=True)
