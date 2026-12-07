
import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
from groq import Groq

st.set_page_config(
    page_title="Marketing Campaign Reporter",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Marketing Campaign Performance Reporter")
st.write("Analyze campaign performance with Pandas and Groq AI.")

REQUIRED_COLUMNS = [
    "campaign_id", "channel", "start_date",
    "spend", "impressions", "clicks", "conversions"
]


# 1. Secure API key
def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GROQ_API_KEY")


# 2. Calculate KPIs using Pandas
def safe_divide(numerator, denominator):
    if denominator == 0:
        return "N/A"
    return numerator / denominator


def calculate_kpis(df):
    result = df.copy()

    result["CTR (%)"] = (
        result.apply(
            lambda r: safe_divide(
                r["clicks"], r["impressions"]
            ),
            axis=1
        )
    )

    result["Conversion Rate (%)"] = (
        result.apply(
            lambda r: safe_divide(
                r["conversions"], r["clicks"]
            ),
            axis=1
        )
    )

    result["CPC (INR)"] = result.apply(
        lambda r: safe_divide(
            r["spend"], r["clicks"]
        ),
        axis=1
    )

    result["CPA (INR)"] = result.apply(
        lambda r: safe_divide(
            r["spend"], r["conversions"]
        ),
        axis=1
    )

    return result


# 3. Upload CSV
uploaded_file = st.file_uploader(
    "Upload your campaigns.csv file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()

        if df.empty:
            st.error("The uploaded CSV is empty.")
            st.stop()

        if df["campaign_id"].isna().any():
            st.error("Campaign IDs cannot be empty.")
            st.stop()

        if df["campaign_id"].duplicated().any():
            st.error("Duplicate campaign IDs found.")
            st.stop()

        numeric_cols = [
            "spend", "impressions", "clicks",
            "conversions"
        ]

        for col in numeric_cols:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        if df[numeric_cols].isna().any().any():
            st.error("Invalid or missing numeric values.")
            st.stop()

        if (df[numeric_cols] < 0).any().any():
            st.error("Negative values are not allowed.")
            st.stop()

        if (df["clicks"] > df["impressions"]).any():
            st.error("Clicks cannot exceed impressions.")
            st.stop()

        if (df["conversions"] > df["clicks"]).any():
            st.error("Conversions cannot exceed clicks.")
            st.stop()

        df["start_date"] = pd.to_datetime(
            df["start_date"], errors="coerce"
        )

        if df["start_date"].isna().any():
            st.error("Invalid campaign dates found.")
            st.stop()

        st.success("CSV uploaded and validated!")

        st.subheader("Campaign Dataset")
        st.dataframe(df, use_container_width=True)

        # 4. Calculate KPIs
        kpi_df = calculate_kpis(df)

        st.subheader("Campaign Performance")

        # Sort numeric CPA, placing N/A last
        kpi_df["_sort_cpa"] = pd.to_numeric(
            kpi_df["CPA (INR)"], errors="coerce"
        )

        kpi_df = kpi_df.sort_values(
            "_sort_cpa", na_position="last"
        )

        display_df = kpi_df.drop(
            columns=["_sort_cpa"]
        )

        st.dataframe(
            display_df,
            use_container_width=True
        )

        # 5. Overall KPI cards
        total_spend = df["spend"].sum()
        total_impressions = df["impressions"].sum()
        total_clicks = df["clicks"].sum()
        total_conversions = df["conversions"].sum()

        ctr = safe_divide(
            total_clicks, total_impressions
        )

        cvr = safe_divide(
            total_conversions, total_clicks
        )

        cpc = safe_divide(
            total_spend, total_clicks
        )

        cpa = safe_divide(
            total_spend, total_conversions
        )

        st.subheader("Overall Marketing KPIs")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Spend", f"₹{total_spend:,.2f}"
        )

        c2.metric(
            "CTR",
            "N/A" if ctr == "N/A" else f"{ctr*100:.2f}%"
        )

        c3.metric(
            "Cost Per Click",
            "N/A" if cpc == "N/A" else f"₹{cpc:.2f}"
        )

        c4.metric(
            "Cost Per Conversion",
            "N/A" if cpa == "N/A" else f"₹{cpa:.2f}"
        )

        # 6. Channel analysis
        channel_df = df.groupby("channel").agg(
            spend=("spend", "sum"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum")
        ).reset_index()

        channel_df["CTR (%)"] = (
            channel_df.apply(
                lambda r: (
                    "N/A" if r["impressions"] == 0
                    else round(
                        r["clicks"] / r["impressions"] * 100, 2
                    )
                ),
                axis=1
            )
        )

        channel_df["CPA (INR)"] = (
            channel_df.apply(
                lambda r: (
                    "N/A" if r["conversions"] == 0
                    else round(
                        r["spend"] / r["conversions"], 2
                    )
                ),
                axis=1
            )
        )

        st.subheader("Channel Analysis")
        st.dataframe(channel_df, use_container_width=True)

        fig = px.bar(
            channel_df,
            x="channel",
            y="spend",
            title="Marketing Spend by Channel"
        )
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(
            channel_df,
            x="channel",
            y="conversions",
            title="Conversions by Channel"
        )
        st.plotly_chart(fig2, use_container_width=True)

        # 7. AI Report Generation
        st.subheader("AI Executive Report")

        if st.button("Generate AI Report"):

            api_key = get_api_key()

            if not api_key:
                st.error("Groq API key is missing.")
                st.stop()

            # Select only necessary calculated rows
            ai_data = display_df.head(10).to_dict(
                orient="records"
            )

            worst_data = display_df.tail(10).to_dict(
                orient="records"
            )

            prompt = f"""
You are a marketing performance analyst.

Use only the supplied calculated campaign KPIs.

IMPORTANT:
Do not calculate or change any KPI.
Do not invent numbers.
Treat N/A as unavailable.
Identify the best and worst campaigns based
on the supplied data.

Return:
1. Executive summary (maximum 200 words).
2. Budget shift recommendations between channels
   with reasons grounded in the supplied data.
3. A five-slide review meeting outline.

Label recommendations as suggestions, not guarantees.

Calculated campaign data:
{json.dumps(ai_data, default=str)}

Worst campaign data:
{json.dumps(worst_data, default=str)}

Channel performance:
{channel_df.to_json(orient="records")}
"""

            try:
                client = Groq(api_key=api_key)

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.2
                )

                report = response.choices[0].message.content

                if not report:
                    st.error("AI returned an empty report.")
                else:
                    st.markdown(report)

                    st.download_button(
                        "Download AI Report",
                        report,
                        file_name="campaign_report.md",
                        mime="text/markdown"
                    )

            except Exception as e:
                st.error(f"Groq API error: {e}")

        # 8. Download KPI report
        csv_data = display_df.to_csv(index=False)

        st.download_button(
            "Download KPI Results",
            csv_data,
            file_name="campaign_kpi_report.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Unable to process CSV: {e}")

else:
    st.info("Upload a valid campaigns.csv file to begin.")

st.caption(
    "AI recommendations are suggestions, not guarantees. "
    "All KPIs are calculated using Pandas."
)
