import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# 📦 Wczytaj modele i dane
regressors = joblib.load("regressors.pkl")
df = pd.read_csv("SP1.csv")
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values("Date").reset_index(drop=True)

# ⚽ Funkcja formy drużyny
def get_team_form(df, team, current_date, last_n=5):
    past_home = df[(df['HomeTeam'] == team) & (df['Date'] < current_date)]
    past_away = df[(df['AwayTeam'] == team) & (df['Date'] < current_date)]
    past_games = pd.concat([past_home, past_away]).sort_values("Date").tail(last_n)

    if past_games.empty:
        return None

    goals_scored = np.where(past_games['HomeTeam'] == team, past_games['FTHG'], past_games['FTAG']).mean()
    goals_conceded = np.where(past_games['HomeTeam'] == team, past_games['FTAG'], past_games['FTHG']).mean()
    shots = np.where(past_games['HomeTeam'] == team, past_games['HS'], past_games['AS']).mean()
    shots_on_target = np.where(past_games['HomeTeam'] == team, past_games['HST'], past_games['AST']).mean()
    corners = np.where(past_games['HomeTeam'] == team, past_games['HC'], past_games['AC']).mean()

    points, wins, draws, losses = [], 0, 0, 0
    for _, row in past_games.iterrows():
        if row['HomeTeam'] == team:
            if row['FTR'] == 'H': points.append(3); wins+=1
            elif row['FTR'] == 'D': points.append(1); draws+=1
            else: points.append(0); losses+=1
        else:
            if row['FTR'] == 'A': points.append(3); wins+=1
            elif row['FTR'] == 'D': points.append(1); draws+=1
            else: points.append(0); losses+=1
    form_points = np.mean(points)
    total = len(past_games)
    win_rate = wins / total
    draw_rate = draws / total
    loss_rate = losses / total
    last_result = points[-1] if points else 0

    return (goals_scored, goals_conceded, shots, shots_on_target, corners,
            form_points, win_rate, draw_rate, loss_rate, last_result)


# 🎛️ Interfejs
st.set_page_config(page_title="⚽ Predykcje meczowe", layout="wide")
st.title("⚽ Predykcje meczowe")

teams = sorted(set(df['HomeTeam']).union(set(df['AwayTeam'])))
home_team = st.selectbox("Drużyna gospodarzy", teams)
away_team = st.selectbox("Drużyna gości", teams)
date = df['Date'].max() + pd.Timedelta(days=1)

if st.button("🔮 Przewiduj wynik"):
    home_stats = get_team_form(df, home_team, date)
    away_stats = get_team_form(df, away_team, date)

    if home_stats and away_stats:
        X_new = pd.DataFrame([{
            'HomeGoalsScored': home_stats[0],
            'HomeGoalsConceded': home_stats[1],
            'HomeShots': home_stats[2],
            'HomeShotsOnTarget': home_stats[3],
            'HomeCorners': home_stats[4],
            'HomeFormPoints': home_stats[5],
            'HomeWinRate': home_stats[6],
            'HomeDrawRate': home_stats[7],
            'HomeLossRate': home_stats[8],
            'HomeLastResult': home_stats[9],
            'AwayGoalsScored': away_stats[0],
            'AwayGoalsConceded': away_stats[1],
            'AwayShots': away_stats[2],
            'AwayShotsOnTarget': away_stats[3],
            'AwayCorners': away_stats[4],
            'AwayFormPoints': away_stats[5],
            'AwayWinRate': away_stats[6],
            'AwayDrawRate': away_stats[7],
            'AwayLossRate': away_stats[8],
            'AwayLastResult': away_stats[9],
            'DiffGoalsScored': home_stats[0]-away_stats[0],
            'DiffGoalsConceded': home_stats[1]-away_stats[1],
            'DiffShots': home_stats[2]-away_stats[2],
            'DiffShotsOnTarget': home_stats[3]-away_stats[3],
            'DiffCorners': home_stats[4]-away_stats[4],
            'DiffFormPoints': home_stats[5]-away_stats[5],
            'DiffWinRate': home_stats[6]-away_stats[6],
        }])

        # 🔢 Predykcje
        pred_home_goals = round(regressors['HomeGoals'].predict(X_new)[0], 2)
        pred_away_goals = round(regressors['AwayGoals'].predict(X_new)[0], 2)
        pred_total_goals = round(pred_home_goals + pred_away_goals, 2)

        # 🧮 Wynik meczu i typ
        if pred_home_goals > pred_away_goals:
            match_result = "1"  # Gospodarz
        elif pred_home_goals < pred_away_goals:
            match_result = "2"  # Gość
        else:
            match_result = "X"  # Remis

        # 🎨 Sekcja wyniku – estetyczny układ
        st.markdown("### 📊 Przewidywany wynik meczu")
        st.markdown(
            f"""
            <div style="text-align:center; margin-top:25px; margin-bottom:10px;">
                <span style="font-size:22px; font-weight:bold;">{home_team}</span>
                <span style="font-size:28px; margin:0 15px;">{pred_home_goals} : {pred_away_goals}</span>
                <span style="font-size:22px; font-weight:bold;">{away_team}</span>
            </div>
            <div style="text-align:center; font-size:24px; margin-top:10px;">
                Typ: <span style="font-weight:bold; color:#007bff;">{match_result}</span>
            </div>
            <div style="text-align:center; color:gray; font-size:16px; margin-top:5px;">
                Łączna liczba goli: <b>{pred_total_goals}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 📊 Przewidywane statystyki
        labels = ['Strzały', 'Celne strzały', 'Rzuty rożne']
        pred_shots_h = regressors['HomeShots'].predict(X_new)[0]
        pred_shots_a = regressors['AwayShots'].predict(X_new)[0]
        pred_sot_h = regressors['HomeShotsOnTarget'].predict(X_new)[0]
        pred_sot_a = regressors['AwayShotsOnTarget'].predict(X_new)[0]
        pred_corners_h = regressors['HomeCorners'].predict(X_new)[0]
        pred_corners_a = regressors['AwayCorners'].predict(X_new)[0]

        home_values = [pred_shots_h, pred_sot_h, pred_corners_h]
        away_values = [pred_shots_a, pred_sot_a, pred_corners_a]

        x = np.arange(len(labels))
        width = 0.35
        fig, ax = plt.subplots(figsize=(6, 4))
        bars_home = ax.bar(x - width/2, home_values, width, label=home_team, color='#1f77b4')
        bars_away = ax.bar(x + width/2, away_values, width, label=away_team, color='#d62728')

        max_height = max(home_values + away_values)
        ax.set_ylim(0, max_height + 3)
        ax.set_ylabel('Liczba', fontsize=12)
        ax.set_title('📈 Przewidywane statystyki meczowe', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.3)

        for bar in bars_home + bars_away:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{bar.get_height():.1f}", ha='center', va='bottom', fontsize=10)

        st.pyplot(fig)

    else:
        st.warning("Brak wystarczających danych o formie drużyn.")
