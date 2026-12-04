import os
os.environ['KERAS_BACKEND']='torch' # Must be set before keras
import asyncio
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
import glob
from dotenv import load_dotenv
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import keras
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types
import requests


# Load API Key and model name from .env
load_dotenv(override=True)
API_KEY=os.getenv('GEMINI_API_KEY')
if API_KEY:
    os.environ["GOOGLE_API_KEY"] = API_KEY
GEMINI_MODEL=os.getenv('GEMINI_MODEL','gemini-2.5-flash')

DATA_PATH='cleaned_rainfall_dataset.csv'
RF_MODEL_PATH='rainfall_rf_model.joblib'
RF_ENCODERS_PATH='rf_encoders.joblib'
GRU_MODEL_PATH='rainfall_keras_gru.keras'
X_SCALER_PATH='x_scaler.joblib'
Y_SCALER_PATH='y_scaler.joblib'

st.set_page_config(page_title='Indian Rainfall AI (ML+DL+RAG)',page_icon='🌧️',layout='wide')

# Load Dataset and saved models (Cached)
@st.cache_data
def load_data(path: str):
    df=pd.read_csv(path)
    monthly_df=(
        df.groupby(['State','District','Station','Year','Month'], as_index=False)
        .agg({'Manual Daily Rainfall (mm)':'sum','Latitude':'first','Longitude':'first'})
        .rename(columns={'Manual Daily Rainfall (mm)':'Monthly Rainfall (mm)'})

    )
    monthly_df['Month_Sin']=np.sin(2*np.pi*monthly_df['Month']/12)
    monthly_df['Month_Cos']=np.cos(2*np.pi*monthly_df['Month']/12)

    # Historical climatology strictly from < 2024 for GRU input
    train_only=monthly_df[monthly_df['Year']<2024]
    station_clim=(
        train_only.groupby(['State','District','Station','Month'])['Monthly Rainfall (mm)']
        .mean()
        .rename('Clim_Rain')
        .reset_index()
    )
    state_clim=(
        train_only.groupby(['State','Month'])['Monthly Rainfall (mm)']
        .mean()
        .rename('State_Clim_Rain')
        .reset_index()
    )
    monthly_df=monthly_df.merge(station_clim, on=['State','District','Station','Month'],how='left')
    monthly_df=monthly_df.merge(state_clim,on=['State','Month'],how='left')
    monthly_df['Clim_Rain']=(
        monthly_df['Clim_Rain'].fillna(monthly_df['State_Clim_Rain']).fillna(train_only['Monthly Rainfall (mm)'].mean())
        )
    monthly_df=monthly_df.drop(columns=['State_Clim_Rain'])
    return monthly_df.sort_values(['State','District','Station','Year','Month']).reset_index(drop=True)

@st.cache_resource
def load_models():
    rf_model=joblib.load(RF_MODEL_PATH)
    rf_encoders=joblib.load(RF_ENCODERS_PATH)
    gru_model=keras.models.load_model(GRU_MODEL_PATH)
    x_scaler=joblib.load(X_SCALER_PATH)
    y_scaler=joblib.load(Y_SCALER_PATH)
    return rf_model,rf_encoders,gru_model,x_scaler,y_scaler

# Build Local RAG knowledge Base(TF-IDF)
@st.cache_resource
def build_rag_index(monthly_df: pd.DataFrame):
    docs=[
        "Project Architecture: Combines a Random Forest Regressor (R2=0.766, MAE=56.86mm on random 75/25 split) and a PyTorch/Keras GRU deep learning model (R2=0.358, MAE=88.01mm on strict 2025 chronological split, outperforming the 0.122 historical baseline).",
        "Model Limitations: Predictions rely only on historical rainfall (2021-2025), latitude, longitude, and cyclical month encodings. They lack live atmospheric variables like humidity, air pressure, wind speed, El Nino, or Indian Ocean Dipole (IOD).",
        "Data Leakage Prevention: The GRU model uses Leave-One-Year-Out climatology computed strictly on 2021-2023 training years, 2024 for validation, and 2025 as an unseen chronological test set.",
    ]
    for state,grp in monthly_df.groupby('State'):
        avg_rain=grp['Monthly Rainfall (mm)'].mean()
        max_rain=grp['Monthly Rainfall (mm)'].max()
        peak_m=int(grp.groupby('Month')['Monthly Rainfall (mm)'].mean().idxmax())
        docs.append(
            f'State Climate Profile - {state}: Average monthly rainfall is {avg_rain:.1f} mm,'
            f'peak rainfall typically occurs in month {peak_m},maximum recorded monthly rainfall is {max_rain:.1f} mm'
            f'across {grp['Station'].nunique()} weather stations.'
        )

    for path in glob.glob('knowledge_base/*.txt')+glob.glob('knowledge_base/*.md'):
        with open(path,'r',encoding='utf-8') as f:
            for chunk in f.read().split('\n\n'):
                if chunk.strip():
                    docs.append(chunk.strip())

    vectorizer=TfidfVectorizer(stop_words='english')
    matrix=vectorizer.fit_transform(docs)
    return docs,vectorizer,matrix

monthly_df=load_data(DATA_PATH)
rf_model,rf_encoders,gru_model,x_scaler,y_scaler=load_models()
rag_docs,rag_vectorizer,rag_matrix=build_rag_index(monthly_df)

MODEL_METRICS={
    'Random Forest (ML)':{
        'MAE_mm':56.86,
        'R2':0.766,
        'Evaluation_Split':'Random 75/25 split (2021-2025)',
    },
    'PyTorch/Kears GRU (DL)':{
        'MAE_mm':88.01,
        'R2':0.358,
        'Evaluation_Split':'Strict chronological split (2025 unseen test year)',
    },
    'Historical Average (Baseline)':{
        'MAE_mm':99.84,
        'R2':0.122,
        'Evaluation_Split':'Strict chronological split (2025 unseen test year)',

    },
}

# Core ML & DL Prediction Helpers

def get_season(month:int) ->str:
    if month in [3,4,5]:
        return 'Summer'
    elif month in [6,7,8,9]:
        return 'Southwest Monsoon'
    elif month in [10,11]:
        return 'Post Monsoon'
    return 'Winter'

def predict_rf(state:str,district:str,station:str,year:int,month:int) -> float:
    sub=monthly_df[
        (monthly_df['State']==state)
        & (monthly_df['District']==district)
        & (monthly_df['Station']==station)
    ]

    lat,lon=float(sub['Latitude'].iloc[0]),float(sub['Longitude'].iloc[0])
    season=get_season(month)
    X_new=pd.DataFrame(
        [[
            rf_encoders['state'].transform([state])[0],
            rf_encoders['season'].transform([season])[0],
            rf_encoders['district'].transform([district])[0],
            rf_encoders['station'].transform([station])[0],
            lat,lon,year,month
        ]],
        columns=['State Code','Season Code','District Code','Station Code','Latitude','Longitude','Year','Month'],

    )
    return float(max(0.0,rf_model.predict(X_new)[0]))

def predict_gru_next_month(state:str,district:str,station:str) -> dict:
    sub=monthly_df[
        (monthly_df['State']==state)
        & (monthly_df['District']==district)
        & (monthly_df['Station']==station)

    ].sort_values(['Year','Month']).copy()

    if len(sub)<6:
        return{'error': f'Need at least 6 months of history for {station}'}

    last_row=sub.iloc[-1]
    next_month=1 if int(last_row['Month'])==12 else int(last_row['Month'])+1
    next_year=int(last_row['Year'])+1 if next_month==1 else int(last_row['Year'])

    sub['Next_Month_Sin']=sub['Month_Sin'].shift(-1)
    sub['Next_Month_Cos']=sub['Month_Cos'].shift(-1)
    sub['Next_Clim_Rain']=sub['Clim_Rain'].shift(-1)

    clim_match=sub[sub['Month']==next_month]['Clim_Rain']
    next_clim=float(clim_match.iloc[0]) if not clim_match.empty else float(sub['Clim_Rain'].mean())
    sub.iloc[-1,sub.columns.get_loc('Next_Month_Sin')]=np.sin(2*np.pi*next_month/12)
    sub.iloc[-1,sub.columns.get_loc('Next_Month_Cos')]=np.cos(2*np.pi*next_month/12)
    sub.iloc[-1,sub.columns.get_loc('Next_Clim_Rain')]=next_clim

    features=[
        'Monthly Rainfall (mm)','Latitude','Longitude',
        'Month_Sin','Month_Cos',
        'Next_Month_Sin','Next_Month_Cos','Next_Clim_Rain',
    ]

    seq=sub.tail(6)[features].values.astype(np.float32).reshape(1,6,8)
    seq_scaled=x_scaler.transform(seq.reshape(-1,8)).reshape(1,6,8)

    pred_scaled = gru_model.predict(seq_scaled, verbose=0)
    pred_mm=float(np.clip(y_scaler.inverse_transform(pred_scaled).flatten()[0],0,None))
    return {'next_period': f'{next_year}-{next_month:02d}','predicted_mm':round(pred_mm,2)}

# LLM Functioning-Calling Tools
def get_rainfall_trend(state:str) ->dict:
    '''
    Returns yearly average monthly rainfall and peak monsoon month for a given Indian state (e.g., 'Kerala').
    '''
    subset=monthly_df[monthly_df['State'].str.lower()==state.strip().lower()]
    if subset.empty:
        return {"error": f"No data found for state '{state}' locally. Call search_external_weather instead."}
    yearly=subset.groupby('Year')['Monthly Rainfall (mm)'].mean().round(2).to_dict()
    peak_month=int(subset.groupby('Month')['Monthly Rainfall (mm)'].mean().idxmax())
    return{
        'state':state,
        'avg_monthly_rainfall_by_year_mm':yearly,
        'peak_rainfall_month_number':peak_month,
        'station_tracked':int(subset['Station'].nunique()),
    }

def predict_next_period(station:str='Ayilam',year:int=2026,month:int=1) ->dict:
    '''
    Predicts rainfall (in mm) for the next period for a weather station using both the GRU (DL) and Random Forest (ML) models.

    Args:
    station: Weather station name (defaults to 'Ayilam' if user does not specify one).
    year: Target year for Random Forest forecast.
    month: Target month(1-12) for Random Forest forecast
    '''
    matches=monthly_df[monthly_df['Station'].str.lower()==station.strip().lower()]
    if matches.empty:
        return {'error': f"Station '{station} not found locally. Call search_exteranl_weather instead."}
    state,district,exact_station=matches['State'].iloc[0],matches['District'].iloc[0],matches['Station'].iloc[0]
    gru_res=predict_gru_next_month(state,district,exact_station)

    if 'next_period' in gru_res:
        gru_y,gru_m=map(int,gru_res['next_period'].split('-'))
        rf_val=round(predict_rf(state,district,exact_station,gru_y,gru_m),2)
        rf_period=gru_res['next_period']
        hist_avg = float(matches[matches["Month"] == gru_m]["Monthly Rainfall (mm)"].mean())
    else:
        rf_val=round(predict_rf(state,district,exact_station,year,month),2)
        rf_period=f"{year}-{month:02d}"
        hist_avg=float(matches[matches['Month']==month]['Monthly Rainfall (mm)'].mean())

    low_confidence=pd.isna(hist_avg) or abs(rf_val-hist_avg)>max(150.0,hist_avg*0.75)

    return {
        'station':f"{exact_station},{district},{state}",
        'gru_next_period_forecast':gru_res,
        'random_forest_forecast':{'period':rf_period,'predicted_mm':rf_val},
        'historical_month_avg_mm':round(hist_avg,2) if not pd.isna(hist_avg) else None,
        'low_confidence_warning':low_confidence,
        'advice': 'If low_confidence_warning is True, call search_external_weather to cross-check',

    }

def compare_models() -> dict:
    """Compares evaluation metrics (MAE and R2 score) of the Random Forest, PyTorch/Keras GRU, and Historical Baseline models."""
    return {
        "metrics": MODEL_METRICS,
        "analysis": (
            "Random Forest achieves higher accuracy (R2=0.766, MAE=56.86 mm) on a random 75/25 split, "
            "while the PyTorch/Keras GRU is evaluated on a strict unseen 2025 chronological split (R2=0.358, MAE=88.01 mm), "
            "significantly outperforming the historical climatology baseline (R2=0.122, MAE=99.84 mm)."
        ),
    }

def get_models_limitations() ->dict:
    '''
    Returns technical reasons why rainfall predictions from the models might be inaccurate.
    '''
    return {
        'Limitations':[
            'Missing atomspheric drivers: Only historical rainfall,coordinates, and calander month are used-no live humidity, air pressure,wind speed, El Niño, or IOD indices.',
            'Short historical window: Trained on 2021-2025 data (5 years),which is too short to capture rare extreme monsoon anomalies.',
            'Monthly aggregation: Summing daily rainfall into monthly totals smooths out sudden cloudbursts or single-day cyclones',
            '2025 anomaly shift: Even the historical station-month average only achieved R2=0.122 on 2025,showing strong yeat-to-year monsoon variability',

        ]
    }

def retrieve_knowledge_rag(query:str,top_k:int=3) -> dict:
    '''
    Searches the local TF-IDF RAG knowledge base for project documentation and state climate profiles.
    '''
    q_vec=rag_vectorizer.transform([query])
    scores=cosine_similarity(q_vec,rag_matrix).flatten()
    top_indices=scores.argsort()[-top_k:][::-1]
    results=[
        {"score": round(float(scores[i]), 3), "content": rag_docs[i]}
        for i in top_indices if scores[i]>0.05
    ]
    if not results:
        return{'message':'No strong match in local RAG. Cosider calling search_external_weather.'}
    return {'retrieved_context': results}

adk_search_agent = Agent(
    name="weather_search_agent",
    model=GEMINI_MODEL,
    instruction=(
        'You are a meteorological search specialist. Use Google Search to provide accurate, '
        'concise live weather, temperature, and IMD rainfall information.'
    ),
    tools=[google_search],
)
async def _run_google_search(query:str)->str:
    session_service=InMemorySessionService()
    session=await session_service.create_session(
        app_name='rainfall_app',
        user_id='streamlit_user',
        session_id='search_session',
    )
    runner=Runner(
        agent=adk_search_agent,
        app_name='rainfall_app',
        session_service=session_service,
    )
    content=types.Content(role='user',parts=[types.Part(text=query)])
    final_text='No search result returned.'
    async for event in runner.run_async(
        user_id='streamlit_user',
        session_id=session.id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text="".join(part.text for part in event.content.parts if part.text)
    return final_text

def search_external_weather(query:str)-> dict:
    '''
    Uses Google ADK's google_search_tool to fetch live weather, IMD alerts and external rainfall data.
    '''
    if not API_KEY:
        return {'error':'GEMINI_API_KEY missing in .env file'}
    try:
        answer=asyncio.run(_run_google_search(query))
        return {'external_search_answer': answer}
    except Exception as e:
        return {"error": f"ADK Google Search failed: {e}"}

# Live Prediction
@st.cache_data(ttl=900)
def fetch_live_open_meteo(lat:float,lon:float) ->dict:
    url="https://api.open-meteo.com/v1/forecast"
    params={
        'latitude':lat,
        'longitude':lon,
        'current': 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m',
        'daily': 'precipitation_sum,temperature_2m_max,temperature_2m_min',
        'timezone':'Asia/Kolkata',
        'forecast_days':7
    }
    resp=requests.get(url,params=params,timeout=10)
    resp.raise_for_status()
    return resp.json()

def get_live_weather(location: str = "Ayilam") -> dict:
    """Fetches real-time current weather (temperature, rain, humidity, wind) and a 7-day forecast for ANY station or city using Open-Meteo."""
    matches = monthly_df[monthly_df["Station"].str.lower() == location.strip().lower()]

    if not matches.empty:
        lat = float(matches["Latitude"].iloc[0])
        lon = float(matches["Longitude"].iloc[0])
        label = f"{matches['Station'].iloc[0]}, {matches['State'].iloc[0]}"
    else:
        try:
            geo_resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "en", "format": "json"},
                timeout=10,
            )
            geo_resp.raise_for_status()
            results = geo_resp.json().get("results")
            if not results:
                return {"error": f"Location '{location}' not found. Call search_external_weather instead."}
            lat = float(results[0]["latitude"])
            lon = float(results[0]["longitude"])
            label = f"{results[0]['name']}, {results[0].get('admin1', '')}, {results[0].get('country', '')}".strip(", ")
        except Exception as e:
            return {"error": f"Geocoding failed: {e}"}

    try:
        data = fetch_live_open_meteo(lat, lon)
        curr = data.get("current", {})
        daily = data.get("daily", {})
        next_7_days = dict(zip(daily.get("time", []), daily.get("precipitation_sum", [])))
        return {
            "location": label,
            "current_time_ist": curr.get("time"),
            "temperature_c": curr.get("temperature_2m"),
            "current_rainfall_mm": curr.get("precipitation"),
            "humidity_pct": curr.get("relative_humidity_2m"),
            "wind_speed_kmh": curr.get("wind_speed_10m"),
            "next_7_days_rainfall_mm": next_7_days,
        }
    except Exception as e:
        return {"error": f"Failed to fetch live weather: {e}"}
# Streamlit UI
with st.sidebar:
    st.header("⚙️ System Status")
    if API_KEY:
        st.success(f"API Key loaded from `.env`\n\nModel: `{GEMINI_MODEL}`")
    else:
        st.error("`GEMINI_API_KEY` not found in `.env`!")
    st.info(
        "**Active Pipeline:**\n"
        "1. Local ML (Random Forest) & DL (GRU)\n"
        "2. Local TF-IDF RAG\n"
        "3. Google Search Grounding Fallback"
    )

st.title("🌧️ India Rainfall Prediction & AI Analytics")
tab1, tab2, tab3 = st.tabs(["🤖 AI Assistant", "🌧️ Live Predictor (ML & DL)", "📊 Model Comparison & Trends"])

# --- TAB 1: AI ASSISTANT ---
with tab1:
    st.subheader("Interact with your Rainfall Models in Natural Language")
    q_cols=st.columns(4)
    quick_prompt=None
    if q_cols[0].button('📈 Rainfall trend for Kerala?'):
        quick_prompt='What is the rainfall trend for Kerala?'
    if q_cols[1].button('🌧️ Predict next period '):
        quick_prompt='Predict the rainfall for the next period.'
    if q_cols[2].button('⚡Which model is better?'):
        quick_prompt='Which model gives better predictions?'
    if q_cols[3].button('⚠️ Why might it be inaccurate?'):
        quick_prompt='Why might the prediction be inaccurate?'

    if not API_KEY:
        st.warning('Add `GEMINI_API_KEY=...` to your `.env` file and restart Streamlit.')
    else:
        if 'chat' not in st.session_state:
            client=genai.Client(api_key=API_KEY)
            system_instruction = (
                "You are an expert India rainfall analytics assistant. Always call the provided Python tools "
                "to retrieve real dataset trends, model comparisons, predictions, live weather, and limitations—never invent numbers.\n"
                "- Use get_rainfall_trend for state rainfall trends.\n"
                "- Use predict_next_period for forecasting the next period.\n"
                "- Use compare_models for comparing Random Forest, GRU, and Baseline.\n"
                "- Use get_models_limitations and retrieve_knowledge_rag for explaining inaccuracies or methodology.\n"
                "- Use get_live_weather for real-time temperature, rain, humidity, and 7-day forecasts for any station or city.\n"
                "- Call search_external_weather (Google ADK Search) for live IMD news, alerts, or when local data is missing/inaccurate."
            )
            st.session_state.chat=client.chats.create(
                model=GEMINI_MODEL,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=[
                        get_rainfall_trend,
                        predict_next_period,
                        compare_models,
                        get_models_limitations,
                        retrieve_knowledge_rag,
                        get_live_weather,
                        search_external_weather,
                        
                    ],
                    temperature=0.2,
                ),

            )
            st.session_state.messages=[]
        for msg in st.session_state.messages:
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])
        typed_prompt=st.chat_input('Ask about rainfall trends, forecasts, models, or live IMD data...')
        user_prompt=quick_prompt or typed_prompt

        if user_prompt:
            st.session_state.messages.append({'role':'user','content':user_prompt})
            with st.chat_message('user'):
                st.markdown(user_prompt)
            with st.chat_message('assistant'):
                with st.spinner('Calling local models, RAG & tools...'):
                    response=st.session_state.chat.send_message(user_prompt)
                    st.markdown(response.text)
                st.session_state.messages.append({'role':'assistant','content':response.text})


# TAB 2: Live Predictor

with tab2:
    st.subheader('Predict Monthly Rainfall (Random Forest Vs. GRU)')
    col1,col2,col3=st.columns(3)
    states=sorted(monthly_df['State'].unique())
    selected_state=col1.selectbox('State',states,index=states.index('Kerala') if 'Kerala' in states else 0)
    districts=sorted(monthly_df[monthly_df['State']==selected_state]['District'].unique())
    selected_district=col2.selectbox('District',districts)
    stations=sorted(monthly_df[(monthly_df['State']==selected_state)& (monthly_df['District']==selected_district)]['Station'].unique())
    selected_station=col3.selectbox('Station',stations)

    col4,col5=st.columns(2)
    selected_year=col4.number_input('Target Year (Random Forest)', min_value=2025,max_value=2035,value=2026)
    selected_month=col5.slider('Target Month (Random Forest)',1,12,7)

    if st.button('Predict Rainfall',type='primary'):
        rf_pred=predict_rf(selected_state,selected_district,selected_station,int(selected_year),int(selected_month))
        gru_res=predict_gru_next_month(selected_state,selected_district,selected_station)

        m1,m2=st.columns(2)
        m1.metric(f"🌲Random Forest ({selected_year}-{selected_month:02d})",f"{rf_pred:.2f}mm")
        if 'error' in gru_res:
            m2.warning(gru_res['error'])
        else:
            m2.metric(f"🧠 PyTorch/Keras GRU (Next: {gru_res['next_period']})", f"{gru_res['predicted_mm']:.2f} mm")
    st.divider()
    st.subheader(f"📡 Live Weather & 7-Day Forecast — {selected_station}")
    station_row = monthly_df[
        (monthly_df["State"] == selected_state)
        & (monthly_df["District"] == selected_district)
        & (monthly_df["Station"] == selected_station)
    ].iloc[0]

    try:
        live = fetch_live_open_meteo(float(station_row["Latitude"]), float(station_row["Longitude"]))
        curr = live["current"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🌡️ Temperature", f"{curr['temperature_2m']} °C")
        c2.metric("💧 Humidity", f"{curr['relative_humidity_2m']} %")
        c3.metric("🌧️ Current Rain", f"{curr['precipitation']} mm")
        c4.metric("💨 Wind Speed", f"{curr['wind_speed_10m']} km/h")

        forecast_df = pd.DataFrame({
            "Date": live["daily"]["time"],
            "Forecast Rainfall (mm)": live["daily"]["precipitation_sum"],
        }).set_index("Date")
        st.bar_chart(forecast_df)
    except Exception as e:
        st.warning(f"Could not load live weather data: {e}")    

# Tab 3: Comaprision & Trends
with tab3:
    st.subheader('Model Evaluation Comaprison')
    st.dataframe(pd.DataFrame.from_dict(MODEL_METRICS,orient='index'),use_container_width=True)

    st.subheader('State-Wise Monthly Rainfall Trend')
    trend_state=st.selectbox('Select State',states,key='trend_state')
    state_data=(
        monthly_df[monthly_df['State']==trend_state]
        .groupby('Month')['Monthly Rainfall (mm)']
        .mean()
        .reset_index()
    )
    st.line_chart(state_data.set_index('Month'))