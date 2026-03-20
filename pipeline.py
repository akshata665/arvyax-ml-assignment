"""
ArvyaX ML Internship Assignment — FINAL PIPELINE
==================================================
Uses real training data (Sample_arvyax_reflective_dataset.xlsx)
and real test data (arvyax_test_inputs_120.xlsx)

Run:
    python pipeline.py
Output:
    predictions.csv
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, StratifiedKFold
import xgboost as xgb

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("="*60)
print("LOADING DATA")
print("="*60)

train = pd.read_excel("Sample_arvyax_reflective_dataset.xlsx")
test  = pd.read_excel("arvyax_test_inputs_120.xlsx")

print(f"Train: {train.shape}  |  Test: {test.shape}")
print(f"\nEmotional state distribution:\n{train['emotional_state'].value_counts()}")
print(f"\nIntensity distribution:\n{train['intensity'].value_counts().sort_index()}")
print(f"\nMissing in train:\n{train.isnull().sum()[train.isnull().sum()>0]}")
print(f"\nMissing in test:\n{test.isnull().sum()[test.isnull().sum()>0]}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. TEXT CLEANING
# ═══════════════════════════════════════════════════════════════════════════════
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    # fix typos observed in real data
    for wrong, right in [('teh ', 'the '), (' tehn ', ' then '), ('tehre', 'there')]:
        text = text.replace(wrong, right)
    return text

train['journal_clean'] = train['journal_text'].apply(clean_text)
test['journal_clean']  = test['journal_text'].apply(clean_text)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("FEATURE ENGINEERING")
print("="*60)

CATEGORICAL_COLS = ['ambience_type', 'time_of_day', 'previous_day_mood',
                    'face_emotion_hint', 'reflection_quality']
NUMERIC_COLS     = ['duration_min', 'sleep_hours', 'energy_level', 'stress_level']
TEXT_COL         = 'journal_clean'

# --- TF-IDF (fit on train + test combined for vocabulary coverage) ---
tfidf = TfidfVectorizer(
    max_features=400,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
)
all_texts = pd.concat([train[TEXT_COL], test[TEXT_COL]]).fillna("").tolist()
tfidf.fit(all_texts)

# --- Domain keyword features (hand-crafted emotion signals) ---
def keyword_features(df):
    t = df[TEXT_COL].fillna("")
    wc = t.str.split().str.len().fillna(0)
    return pd.DataFrame({
        'word_count':         wc,
        'char_count':         t.str.len(),
        'is_very_short':      (wc <= 4).astype(int),
        'has_ellipsis':       t.str.contains(r'\.\.\.').astype(int),
        # state keyword flags
        'kw_calm':            t.str.contains('calm|settled|peaceful|at ease|less tense|grounded|slowed|more settled').astype(int),
        'kw_focused':         t.str.contains('focus|concentrat|think straight|prioriti|locked in|clear|next steps|to.do').astype(int),
        'kw_restless':        t.str.contains('racing|restless|jumping|buzz|wander|distract|unable to stay|antsy|jumpy').astype(int),
        'kw_overwhelmed':     t.str.contains('overwhelm|carrying too much|pressure|piled up|flooded|behind|too much').astype(int),
        'kw_mixed':           t.str.contains('mixed|split|part of me|calmer but|better and not|can.t tell|uneasy|surface but').astype(int),
        'kw_neutral':         t.str.contains("didn't shift|not much|fairly normal|idk|nothing strong|pleasant|at least i paused").astype(int),
        'kw_tired':           t.str.contains('tired|exhausted|drained|heavy|slow|sleepy').astype(int),
        'kw_improved':        t.str.contains('better|helped|shifted|surprised|less chaotic|less tense').astype(int),
        'kw_uncertain':       t.str.contains("couldn't tell|not sure|maybe|kinda|somehow|lowkey|idk").astype(int),
    }).reset_index(drop=True)

# --- Label encode categoricals ---
label_encoders = {}
def encode_cats(df, fit=False):
    df = df.copy()
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("unknown")
        if fit:
            le = LabelEncoder()
            le.fit(list(df[col].unique()) + ['unknown'])
            label_encoders[col] = le
        le = label_encoders[col]
        df[col] = df[col].apply(lambda x: x if x in le.classes_ else 'unknown')
        df[col] = le.transform(df[col])
    return df

train_enc = encode_cats(train, fit=True)
test_enc  = encode_cats(test,  fit=False)

# --- Numeric imputation ---
imputer = SimpleImputer(strategy='median')
imputer.fit(train_enc[NUMERIC_COLS])

def build_features(df_enc, df_orig, text_only=False):
    tfidf_mat = tfidf.transform(df_orig[TEXT_COL].fillna("")).toarray()
    tfidf_df  = pd.DataFrame(tfidf_mat,
                              columns=[f"tfidf_{i}" for i in range(tfidf_mat.shape[1])])
    kw_df     = keyword_features(df_orig)
    if text_only:
        return pd.concat([tfidf_df, kw_df], axis=1)
    num_mat = imputer.transform(df_enc[NUMERIC_COLS])
    num_df  = pd.DataFrame(num_mat, columns=NUMERIC_COLS)
    cat_df  = df_enc[CATEGORICAL_COLS].reset_index(drop=True)
    return pd.concat([tfidf_df, kw_df, num_df, cat_df], axis=1)

X_train      = build_features(train_enc, train)
X_test       = build_features(test_enc,  test)
X_train_text = build_features(train_enc, train, text_only=True)

print(f"Feature matrix shape: {X_train.shape}")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. TARGETS
# ═══════════════════════════════════════════════════════════════════════════════
state_le    = LabelEncoder()
y_state     = state_le.fit_transform(train['emotional_state'])
y_intensity = train['intensity'].values
print(f"\nClasses: {state_le.classes_.tolist()}")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PART 1 — EMOTIONAL STATE CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PART 1: EMOTIONAL STATE — XGBoost + Calibration")
print("="*60)

xgb_clf = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.07,
    subsample=0.85,
    colsample_bytree=0.75,
    min_child_weight=3,
    gamma=0.1,
    use_label_encoder=False,
    eval_metric='mlogloss',
    random_state=42,
    n_jobs=-1,
)
state_clf = CalibratedClassifierCV(xgb_clf, cv=4, method='isotonic')
state_clf.fit(X_train, y_state)

cv_acc = cross_val_score(
    xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.07,
                      use_label_encoder=False, eval_metric='mlogloss',
                      random_state=42, n_jobs=-1),
    X_train, y_state, cv=5, scoring='accuracy'
)
print(f"CV Accuracy: {cv_acc.mean():.3f} ± {cv_acc.std():.3f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. PART 2 — INTENSITY PREDICTION (Ordinal Regression)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PART 2: INTENSITY — XGBoost Regressor (ordinal)")
print("="*60)

xgb_int = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.07,
    subsample=0.85,
    colsample_bytree=0.75,
    random_state=42,
    n_jobs=-1,
)
xgb_int.fit(X_train, y_intensity)

cv_mae = -cross_val_score(
    xgb.XGBRegressor(n_estimators=300, max_depth=4, random_state=42, n_jobs=-1),
    X_train, y_intensity, cv=5, scoring='neg_mean_absolute_error'
)
print(f"CV MAE: {cv_mae.mean():.3f} ± {cv_mae.std():.3f}")
print("Approach: Regression — preserves ordinal structure (1<2<3<4<5)")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. PART 3 — DECISION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PART 3: DECISION ENGINE — What + When")
print("="*60)

def decide(state, intensity, stress, energy, time_of_day):
    s         = str(state).lower()
    tod       = str(time_of_day).lower()
    stress    = float(stress)    if not pd.isna(float(stress))    else 3.0
    energy    = float(energy)    if not pd.isna(float(energy))    else 3.0
    intensity = float(intensity)

    # ── WHAT ──────────────────────────────────────────────────────
    if s == 'overwhelmed' and intensity >= 3:
        what = 'box_breathing'
    elif s == 'overwhelmed':
        what = 'journaling'
    elif s == 'restless' and stress >= 3:
        what = 'box_breathing'
    elif s == 'restless':
        what = 'journaling'
    elif s == 'mixed' and intensity >= 4:
        what = 'box_breathing'
    elif s == 'mixed':
        what = 'journaling'
    elif s == 'focused' and energy >= 3:
        what = 'deep_work'
    elif s == 'focused':
        what = 'light_planning'
    elif s == 'calm' and energy >= 3:
        what = 'light_planning'
    elif s == 'calm':
        what = 'sound_therapy'
    elif s == 'neutral' and energy >= 4:
        what = 'light_planning'
    elif s == 'neutral':
        what = 'rest'
    elif stress >= 4:
        what = 'yoga'
    elif energy >= 4:
        what = 'movement'
    else:
        what = 'sound_therapy'

    # ── WHEN ──────────────────────────────────────────────────────
    if s in ('overwhelmed', 'restless') and intensity >= 4:
        when = 'now'
    elif s == 'mixed' and intensity >= 4:
        when = 'now'
    elif tod in ('morning', 'early_morning') and energy >= 3:
        when = 'now'
    elif tod in ('morning', 'early_morning'):
        when = 'within_15_min'
    elif tod == 'afternoon' and what == 'deep_work':
        when = 'now'
    elif tod in ('evening',) and s in ('overwhelmed', 'restless', 'mixed'):
        when = 'within_15_min'
    elif tod in ('evening', 'night') and s in ('neutral', 'calm'):
        when = 'tonight'
    elif tod == 'night' and s == 'overwhelmed':
        when = 'tomorrow_morning'
    elif stress >= 4:
        when = 'within_15_min'
    else:
        when = 'later_today'

    return what, when


def supportive_message(state, intensity, what, when):
    msgs = {
        'box_breathing':  f"You seem {state} right now (intensity {intensity}/5). "
                          f"Let's slow things down — box breathing can reset your nervous system quickly.",
        'journaling':     f"Your mind seems {state}. Writing it out can help untangle "
                          f"what's sitting heavy and bring clarity.",
        'deep_work':      f"You're in a {state} state — this is a solid window to "
                          f"dive into meaningful, focused work.",
        'light_planning': f"You're in a steady space. Some light planning now can "
                          f"channel your energy in a useful direction.",
        'rest':           f"Your body and mind are asking for rest. That's not "
                          f"giving up — recovery is part of the work.",
        'sound_therapy':  f"When signals are mixed, sound therapy can gently shift "
                          f"your inner state without overwhelming you.",
        'yoga':           f"Stress is elevated. A gentle yoga session can ease the "
                          f"tension and bring you back to yourself.",
        'movement':       f"Your energy is ready — let your body move and let the "
                          f"momentum carry you forward.",
        'grounding':      f"Feeling {state} is okay. A grounding exercise can "
                          f"reconnect you to the present moment.",
    }
    base     = msgs.get(what, f"Take a moment — try {what.replace('_', ' ')}.")
    when_str = when.replace('_', ' ')
    return f"{base} Best time: {when_str}."

# ═══════════════════════════════════════════════════════════════════════════════
# 8. PART 4 — UNCERTAINTY MODELING
# ═══════════════════════════════════════════════════════════════════════════════
def compute_uncertainty(proba, word_count, has_missing, reflection_quality):
    confidence  = float(np.max(proba))
    proba_clean = np.clip(proba, 1e-9, 1.0)
    entropy     = -np.sum(proba_clean * np.log(proba_clean))
    norm_ent    = entropy / np.log(len(proba))  # 0=certain, 1=max uncertain

    # Penalise confidence for known unreliable input signals
    if word_count <= 4:
        confidence = min(confidence, 0.40)
    if str(reflection_quality) == 'vague':
        confidence = min(confidence, 0.55)
    if str(reflection_quality) == 'conflicted':
        confidence = min(confidence, 0.60)

    uncertain_flag = int(
        confidence < 0.50 or
        norm_ent   > 0.65 or
        has_missing          or
        word_count <= 4
    )
    return round(confidence, 3), uncertain_flag

# ═══════════════════════════════════════════════════════════════════════════════
# 9. GENERATE PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("GENERATING PREDICTIONS — 120 real test rows")
print("="*60)

state_probas   = state_clf.predict_proba(X_test)
state_preds    = state_le.inverse_transform(np.argmax(state_probas, axis=1))
intensity_raw  = xgb_int.predict(X_test)
intensity_pred = np.clip(np.round(intensity_raw).astype(int), 1, 5)

test_wc     = test['journal_clean'].str.split().str.len().fillna(0).values
has_missing = test[['previous_day_mood', 'face_emotion_hint']].isnull().any(axis=1).values
refl_qual   = test['reflection_quality'].values

rows = []
for i in range(len(test)):
    conf, unc = compute_uncertainty(
        state_probas[i], test_wc[i], has_missing[i], refl_qual[i]
    )
    what, when = decide(
        state_preds[i], intensity_pred[i],
        test['stress_level'].iloc[i], test['energy_level'].iloc[i],
        test['time_of_day'].iloc[i]
    )
    msg = supportive_message(state_preds[i], intensity_pred[i], what, when)
    rows.append({
        'id':                  test['id'].iloc[i],
        'predicted_state':     state_preds[i],
        'predicted_intensity': int(intensity_pred[i]),
        'confidence':          conf,
        'uncertain_flag':      unc,
        'what_to_do':          what,
        'when_to_do':          when,
        'supportive_message':  msg,
    })

pred_df = pd.DataFrame(rows)
pred_df.to_csv("predictions.csv", index=False)

print(pred_df.to_string())
print(f"\n✅ Saved {len(pred_df)} predictions → predictions.csv")
print(f"\nState distribution:\n{pred_df['predicted_state'].value_counts()}")
print(f"\nAction distribution:\n{pred_df['what_to_do'].value_counts()}")
print(f"\nTiming distribution:\n{pred_df['when_to_do'].value_counts()}")
print(f"\nUncertain: {pred_df['uncertain_flag'].sum()} / {len(pred_df)}")
print(f"Mean confidence: {pred_df['confidence'].mean():.3f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 10. CLASSIFICATION REPORT (cross-val)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CLASSIFICATION REPORT (cross-val on train)")
print("="*60)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_p, all_t = [], []
for tr_i, val_i in skf.split(X_train, y_state):
    m = xgb.XGBClassifier(n_estimators=200, max_depth=5, use_label_encoder=False,
                           eval_metric='mlogloss', random_state=42, n_jobs=-1)
    m.fit(X_train.iloc[tr_i], y_state[tr_i])
    all_p.extend(m.predict(X_train.iloc[val_i]))
    all_t.extend(y_state[val_i])
print(classification_report(all_t, all_p,
                             target_names=state_le.classes_))

# ═══════════════════════════════════════════════════════════════════════════════
# 11. ABLATION STUDY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("ABLATION: Text-only vs Text+Metadata")
print("="*60)
m = xgb.XGBClassifier(n_estimators=200, max_depth=5, use_label_encoder=False,
                       eval_metric='mlogloss', random_state=42, n_jobs=-1)
cv_text = cross_val_score(m, X_train_text, y_state, cv=5, scoring='accuracy')
cv_full = cross_val_score(m, X_train,      y_state, cv=5, scoring='accuracy')
print(f"Text-only:        {cv_text.mean():.3f} ± {cv_text.std():.3f}")
print(f"Text + Metadata:  {cv_full.mean():.3f} ± {cv_full.std():.3f}")
print(f"Metadata gain:    {(cv_full.mean()-cv_text.mean())*100:+.1f}%")

# ═══════════════════════════════════════════════════════════════════════════════
# 12. FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("FEATURE IMPORTANCE — Top 20")
print("="*60)
m_fi = xgb.XGBClassifier(n_estimators=200, max_depth=5, use_label_encoder=False,
                          eval_metric='mlogloss', random_state=42, n_jobs=-1)
m_fi.fit(X_train, y_state)
imp   = m_fi.feature_importances_
names = X_train.columns.tolist()
for idx in np.argsort(imp)[::-1][:20]:
    print(f"  {names[idx]:40s}  {imp[idx]:.4f}")

tfidf_sum = imp[[n.startswith('tfidf') for n in names]].sum()
kw_sum    = imp[[n.startswith('kw_')   for n in names]].sum()
meta_sum  = imp[[n in NUMERIC_COLS + CATEGORICAL_COLS for n in names]].sum()
print(f"\n  TF-IDF importance:    {tfidf_sum:.4f}")
print(f"  Keyword flags:        {kw_sum:.4f}")
print(f"  Metadata importance:  {meta_sum:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 13. ERROR ANALYSIS (save failures)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("ERROR ANALYSIS")
print("="*60)
all_p_arr = np.array(all_p)
all_t_arr = np.array(all_t)
errors    = all_p_arr != all_t_arr
print(f"Error rate: {errors.mean()*100:.1f}%  ({errors.sum()} / {len(errors)})")

err_df           = train.copy()
err_df['pred']   = state_le.inverse_transform(all_p_arr)
err_df['true']   = state_le.inverse_transform(all_t_arr)
err_df['error']  = errors.astype(int)
err_df['wc']     = err_df['journal_clean'].str.split().str.len()
err_df[err_df['error']==1].to_csv("error_cases.csv", index=False)

sample = err_df[err_df['error']==1].sample(min(10, errors.sum()), random_state=1)
for _, r in sample.iterrows():
    print(f"\n  TRUE={r['true']:12s} PRED={r['pred']:12s} | wc={r['wc']} stress={r['stress_level']} energy={r['energy_level']}")
    print(f"  Text: \"{r['journal_text'][:100]}\"")

print("\n✅ Pipeline complete!")
