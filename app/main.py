"""Streamlit entry point for INADM."""

import streamlit as st
from pandas.errors import EmptyDataError, ParserError

from inadm.data import load_csv, summarize_csv

st.set_page_config(page_title="INADM", layout="wide")
st.title("INADM")
st.write(
    "Інтелектуальний модуль виявлення аномальної активності в мережевому "
    "трафіку на основі методів машинного навчання. На цьому етапі модуль "
    "перевіряє якість вхідних даних."
)

uploaded_file = st.file_uploader(
    "Завантажте CSV із заголовками стовпців", type=["csv"]
)
if uploaded_file is not None:
    try:
        data = load_csv(uploaded_file)
    except EmptyDataError:
        st.error("CSV порожній або не містить заголовків стовпців.")
    except UnicodeDecodeError:
        st.error("Збережіть CSV у кодуванні UTF-8 і завантажте його знову.")
    except ParserError:
        st.error("Не вдалося прочитати CSV. Перевірте роздільники та лапки.")
    else:
        summary = summarize_csv(data)
        rows, columns, missing, duplicates = st.columns(4)
        rows.metric("Рядки", summary.rows)
        columns.metric("Стовпці", summary.columns)
        missing.metric("Пропущені значення", summary.missing_values)
        duplicates.metric("Дублікати рядків", summary.duplicate_rows)

        st.subheader("Попередній перегляд")
        st.dataframe(data.head(20))
