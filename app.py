import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. 데이터 로드 및 전처리 함수
@st.cache_data
def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df = df.rename(columns={
        'Pregnancies': '임신횟수',
        'Glucose': '혈당',
        'BloodPressure': '혈압',
        'SkinThickness': '피부두께',
        'Insulin': '인슐린',
        'BMI': 'BMI',
        'DiabetesPedigreeFunction': '당뇨유전도',
        'Age': '나이',
        'Outcome': '당뇨여부'
    })

    # 이상치 및 0 값 제거
    df = df[
        (df['혈당'] > 0) &
        (df['혈압'] > 0) &
        (df['BMI'] > 0) &
        (df['나이'] > 0)
    ]

    # 극단치 정리
    df = df[df['혈압'] < 110]
    df = df[df['BMI'] < 60]

    return df

# 2. 스케일링 함수
def scale_features(df, feature_cols):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])
    return X_scaled, scaler

# 3. K-means 군집화 함수
def perform_kmeans_clustering(X_scaled, df, n_clusters, feature_cols, random_state=42):
    kmeans_model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    kmeans_model.fit(X_scaled)
    df['cluster'] = kmeans_model.labels_

    centers = scaler.inverse_transform(kmeans_model.cluster_centers_)
    score = silhouette_score(X_scaled, df['cluster'])
    
    # 군집 구분을 위해 숫자를 문자열(텍스트)로 변환 (차트 색상 구분을 위함)
    df['군집'] = df['cluster'].astype(str) + '번 군집'

    return df, kmeans_model, centers, score

# Streamlit 앱 시작
st.title('당뇨병 환자군 분석기')
st.write('K-평균 군집화를 이용하여 당뇨병 환자를 여러 그룹으로 나눕니다.')

# 데이터 로드
# 데이터 로드 (인터넷에서 바로 가져오기)
# 데이터 로드 (확실하게 살아있는 공식 원본 주소로 변경)
data_path = 'https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv' # 로컬 환경에 맞춰 상대 경로로 수정했습니다.

try:
    df_raw = load_and_preprocess_data(data_path)
    st.subheader('원본 데이터 미리보기 (전처리 후)')
    st.dataframe(df_raw.head())
except FileNotFoundError:
    st.error(f"데이터 파일을 찾을 수 없습니다. `diabetes.csv` 파일을 `app.py`와 같은 폴더에 넣어주세요.")
    st.stop()

# 군집화에 사용할 특성
feature_cols = ['혈당', '혈압', 'BMI', '나이']

X_scaled, scaler = scale_features(df_raw, feature_cols)

st.sidebar.header('군집화 설정')
n_clusters = st.sidebar.slider('군집 개수 (K) 선택', 2, 10, 3)

if st.sidebar.button('군집화 실행'):
    df_clustered, kmeans_model, centers, silhouette_score_val = perform_kmeans_clustering(X_scaled, df_raw.copy(), n_clusters, feature_cols)

    st.subheader(f'{n_clusters}개 군집 결과')

    st.write('### 군집 중심점 (역변환된 값)')
    centers_df = pd.DataFrame(centers, columns=feature_cols)
    st.dataframe(centers_df)

    st.write('### 군집별 당뇨여부 교차표')
    st.dataframe(pd.crosstab(df_clustered['cluster'], df_clustered['당뇨여부']))

    st.write(f'### 실루엣 점수: {silhouette_score_val:.3f}')

    st.subheader('군집 결과 시각화')
    st.write('Streamlit 내장 차트를 활용하여 군집을 시각화합니다.')

    # 두 가지 특성 조합으로 시각화 (matplotlib 대신 st.scatter_chart 사용)
    plot_options = [
        ('혈당', 'BMI'), ('혈당', '나이'), ('혈압', 'BMI'), ('혈압', '나이'), ('BMI', '나이')
    ]

    for x_col, y_col in plot_options:
        st.write(f"#### 결과: {x_col} vs {y_col}")
        st.scatter_chart(
            data=df_clustered,
            x=x_col,
            y=y_col,
            color='군집'
        )

    st.subheader('새로운 환자 예측')
    st.write('새로운 환자의 정보를 입력하여 어느 군집에 속하는지 예측합니다.')

    col1, col2 = st.columns(2)
    with col1:
        input_glucose = st.number_input('혈당 (Glucose)', min_value=0.0, max_value=200.0, value=100.0, step=1.0)
        input_bloodpressure = st.number_input('혈압 (BloodPressure)', min_value=0.0, max_value=120.0, value=70.0, step=1.0)
    with col2:
        input_bmi = st.number_input('BMI', min_value=0.0, max_value=60.0, value=25.0, step=0.1)
        input_age = st.number_input('나이 (Age)', min_value=0, max_value=100, value=30, step=1)

    new_patient_data = pd.DataFrame([{
        '혈당': input_glucose,
        '혈압': input_bloodpressure,
        'BMI': input_bmi,
        '나이': input_age
    }])

    if st.button('새로운 환자 예측 실행'):
        new_patient_scaled = scaler.transform(new_patient_data)
        predicted_cluster = kmeans_model.predict(new_patient_scaled)[0]
        st.success(f'이 환자는 **{predicted_cluster}번 군집**에 속할 것으로 예측됩니다.')

        # 예측된 환자 위치 시각화 (matplotlib 대신 st.scatter_chart 사용)
        st.write('#### 새로운 환자 위치 시각화 (혈압 vs BMI)')
        
        # 새 환자 데이터 표시용 가공
        new_patient_df = new_patient_data.copy()
        new_patient_df['군집'] = '★ 새 환자 위치'
        
        # 기존 데이터와 결합해서 한 번에 그리기
        df_combined = pd.concat([df_clustered[['혈압', 'BMI', '군집']], new_patient_df[['혈압', 'BMI', '군집']]], ignore_index=True)
        
        st.scatter_chart(
            data=df_combined,
            x='혈압',
            y='BMI',
            color='군집'
        )