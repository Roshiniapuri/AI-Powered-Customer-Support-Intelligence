
import streamlit as st
import pandas as pd
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Customer Support Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PROJECT PATHS
# =========================================================

CURRENT_DIR = Path(__file__).resolve().parent

if (CURRENT_DIR / "data").exists():
    BASE_DIR = CURRENT_DIR
elif (CURRENT_DIR.parent / "data").exists():
    BASE_DIR = CURRENT_DIR.parent
else:
    st.error("Project data folder not found. Check your project structure.")
    st.stop()

PROCESSED_DIR = BASE_DIR / "data" / "processed"

ANALYTICS_PATH = PROCESSED_DIR / "customer_support_with_clusters.csv"
SENTIMENT_PATH = PROCESSED_DIR / "customer_support_with_sentiment.csv"
RESPONSE_PATH = PROCESSED_DIR / "customer_support_with_response_suggestions.csv"


# =========================================================
# 3. LOAD DATA
# =========================================================

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


try:
    df = load_csv(str(ANALYTICS_PATH))

except FileNotFoundError:
    st.error(f"Analytics dataset not found: {ANALYTICS_PATH}")
    st.stop()

except Exception as error:
    st.error(f"Unable to load analytics dataset: {error}")
    st.stop()


# Required columns

required_columns = [
    "ticket_id",
    "ticket_type",
    "ticket_priority",
    "ticket_status",
    "customer_age",
    "customer_satisfaction_rating",
    "ticket_subject",
    "ticket_description",
    "cluster"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


# Load sentiment data if it is not already present

if SENTIMENT_PATH.exists():

    try:
        sentiment_df = load_csv(str(SENTIMENT_PATH))

        sentiment_columns = ["ticket_id", "sentiment", "sentiment_score"]

        available_columns = [
            col for col in sentiment_columns
            if col in sentiment_df.columns
        ]

        if "ticket_id" in available_columns:

            sentiment_df = sentiment_df[available_columns].drop_duplicates(
                subset="ticket_id",
                keep="last"
            )

            for col in ["sentiment", "sentiment_score"]:
                if col in available_columns and col not in df.columns:
                    df = df.merge(
                        sentiment_df[["ticket_id", col]],
                        on="ticket_id",
                        how="left"
                    )

    except Exception as error:
        st.warning(f"Sentiment data could not be loaded: {error}")


# Add optional columns if unavailable

for col in ["sentiment", "processed_text", "sentiment_score"]:
    if col not in df.columns:
        df[col] = ""


# Load response suggestions

response_available = False

if RESPONSE_PATH.exists():

    try:
        response_df = load_csv(str(RESPONSE_PATH))

        response_columns = [
            "ticket_id",
            "identified_issue",
            "suggested_response",
            "response_status"
        ]

        missing_response_columns = [
            col for col in response_columns
            if col not in response_df.columns
        ]

        if not missing_response_columns:

            response_df = response_df[response_columns].drop_duplicates(
                subset="ticket_id",
                keep="last"
            )

            # Avoid duplicate columns if already merged

            df = df.drop(
                columns=[
                    col for col in response_columns[1:]
                    if col in df.columns
                ],
                errors="ignore"
            )

            df = df.merge(
                response_df,
                on="ticket_id",
                how="left"
            )

            response_available = True

        else:
            st.warning(
                f"Response file is missing columns: {missing_response_columns}"
            )

    except Exception as error:
        st.warning(f"Response suggestions could not be loaded: {error}")

else:
    st.warning(
        "Response suggestions file not found. "
        "Run Notebook 07 to generate it."
    )


# =========================================================
# 4. CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-header {
    background: linear-gradient(110deg, #10243A, #176B87);
    padding: 32px;
    border-radius: 16px;
    margin-bottom: 25px;
    color: white;
}

.main-header h1 {
    color: white;
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 8px;
}

.main-header p {
    color: #D9EAF2;
    font-size: 15px;
}

.section-title {
    color: #10243A;
    font-size: 24px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 20px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E1E8F0;
    padding: 22px;
    border-radius: 14px;
    box-shadow: 0 3px 10px rgba(16,36,58,0.06);
}

div[data-testid="stMetricLabel"] {
    color: #62758A;
}

div[data-testid="stMetricValue"] {
    color: #10243A;
    font-weight: 700;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 18px;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. HEADER
# =========================================================

st.markdown("""
<div class="main-header">
    <h1>🎫 AI-Powered Customer Support Intelligence</h1>
    <p>
        Customer Support Analytics &nbsp; | &nbsp;
        Natural Language Processing &nbsp; | &nbsp;
        Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 6. SIDEBAR FILTERS
# =========================================================

st.sidebar.title("🎫 Support Analytics")

st.sidebar.caption("Explore and filter customer tickets")

st.sidebar.divider()

type_options = sorted(
    df["ticket_type"].dropna().unique().tolist()
)

priority_options = sorted(
    df["ticket_priority"].dropna().unique().tolist()
)

status_options = sorted(
    df["ticket_status"].dropna().unique().tolist()
)

ticket_type = st.sidebar.multiselect(
    "Ticket Type",
    options=type_options,
    default=type_options
)

priority = st.sidebar.multiselect(
    "Ticket Priority",
    options=priority_options,
    default=priority_options
)

status = st.sidebar.multiselect(
    "Ticket Status",
    options=status_options,
    default=status_options
)

st.sidebar.divider()

st.sidebar.caption("AI Customer Support Intelligence")

st.sidebar.caption(f"Dataset records: {len(df):,}")


# =========================================================
# 7. FILTER DATA
# =========================================================

filtered_df = df[
    df["ticket_type"].isin(ticket_type)
    & df["ticket_priority"].isin(priority)
    & df["ticket_status"].isin(status)
].copy()


# =========================================================
# 8. KPI OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-title">Customer Support Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

total_tickets = len(filtered_df)

total_categories = filtered_df["ticket_type"].nunique()

average_age = filtered_df["customer_age"].mean()

average_satisfaction = filtered_df[
    "customer_satisfaction_rating"
].mean()

col1.metric(
    "Total Tickets",
    f"{total_tickets:,}"
)

col2.metric(
    "Ticket Categories",
    total_categories
)

col3.metric(
    "Average Customer Age",
    f"{average_age:.1f}" if pd.notna(average_age) else "N/A"
)

col4.metric(
    "Average Satisfaction",
    f"{average_satisfaction:.2f}"
    if pd.notna(average_satisfaction) else "N/A"
)

st.divider()


# =========================================================
# 9. APPLICATION TABS
# =========================================================

overview_tab, tickets_tab, nlp_tab, response_tab = st.tabs([
    "📊 Ticket Analytics",
    "🔎 Ticket Explorer",
    "🧠 NLP Insights",
    "✍️ Response Assistant"
])


# =========================================================
# TAB 1: TICKET ANALYTICS
# =========================================================

with overview_tab:

    st.markdown(
        '<div class="section-title">Customer Support Analytics</div>',
        unsafe_allow_html=True
    )

    if filtered_df.empty:

        st.warning("No tickets match the selected filters.")

    else:

        st.caption(
            f"Analysis of {len(filtered_df):,} customer support tickets"
        )

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.subheader("Ticket Type Distribution")

                type_counts = (
                    filtered_df["ticket_type"]
                    .value_counts()
                    .rename_axis("Ticket Type")
                    .to_frame("Tickets")
                )

                st.bar_chart(type_counts)

        with col2:

            with st.container(border=True):

                st.subheader("Ticket Priority Distribution")

                priority_counts = (
                    filtered_df["ticket_priority"]
                    .value_counts()
                    .rename_axis("Priority")
                    .to_frame("Tickets")
                )

                st.bar_chart(priority_counts)

        col3, col4 = st.columns(2)

        with col3:

            with st.container(border=True):

                st.subheader("Ticket Status Distribution")

                status_counts = (
                    filtered_df["ticket_status"]
                    .value_counts()
                    .rename_axis("Status")
                    .to_frame("Tickets")
                )

                st.bar_chart(status_counts)

        with col4:

            with st.container(border=True):

                st.subheader("NLP Cluster Distribution")

                cluster_counts = (
                    filtered_df["cluster"]
                    .value_counts()
                    .sort_index()
                    .rename_axis("Cluster")
                    .to_frame("Tickets")
                )

                st.bar_chart(cluster_counts)


# =========================================================
# TAB 2: TICKET EXPLORER
# =========================================================


with tickets_tab:

    st.markdown(
        '<div class="section-title">Search Customer Tickets</div>',
        unsafe_allow_html=True
    )

    search_text = st.text_input(
        "Search by ticket ID, subject or description",
        placeholder="Enter ticket ID or keyword...",
        key="ticket_explorer_search"
    )

    search_results = filtered_df.copy()

    if search_text.strip():

        query = search_text.strip()

        if query.isdigit():
            search_results = search_results[
                search_results["ticket_id"].astype(str) == query
            ]

        else:
            search_results = search_results[
                search_results["ticket_subject"].fillna("").str.contains(
                    query,
                    case=False,
                    na=False,
                    regex=False
                )
                |
                search_results["ticket_description"].fillna("").str.contains(
                    query,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

    st.caption(f"{len(search_results):,} matching tickets")

    display_columns = [
        "ticket_id",
        "ticket_subject",
        "ticket_type",
        "ticket_priority",
        "ticket_status",
        "cluster"
    ]

    st.dataframe(
        search_results[display_columns].head(100),
        width="stretch",
        hide_index=True
    )

    st.caption("Showing up to 100 matching records.")

    st.divider()

    st.subheader("Individual Ticket Analysis")

    ticket_ids = search_results["ticket_id"].dropna().unique()

    if len(ticket_ids) > 0:

        selected_ticket = st.selectbox(
            "Select a Ticket ID",
            ticket_ids,
            key="selected_explorer_ticket"
        )

        ticket = search_results[
            search_results["ticket_id"] == selected_ticket
        ].iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric("Ticket Type", str(ticket["ticket_type"]))
        col2.metric("Priority", str(ticket["ticket_priority"]))
        col3.metric("Status", str(ticket["ticket_status"]))

        with st.container(border=True):

            st.markdown("**Ticket Subject**")
            st.write(ticket["ticket_subject"])

            st.markdown("**Ticket Description**")
            st.write(ticket["ticket_description"])

            st.markdown("**NLP Cluster**")
            st.write(ticket["cluster"])

            if pd.notna(ticket.get("sentiment")):
                st.markdown("**Sentiment**")
                st.write(ticket["sentiment"])

    else:

        st.info("No tickets found. Try another search or change the filters.")



# =========================================================
# TAB 3: NLP INSIGHTS
# =========================================================

with nlp_tab:

    st.markdown(
        '<div class="section-title">Natural Language Processing Insights</div>',
        unsafe_allow_html=True
    )

    text_lengths = (
        filtered_df["processed_text"]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    average_length = (
        text_lengths.mean() if not text_lengths.empty else 0
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Processed Text Length",
        f"{average_length:.1f} words"
    )

    col2.metric(
        "Tickets with Processed Text",
        int(
            (
                filtered_df["processed_text"]
                .fillna("")
                .str.strip() != ""
            ).sum()
        )
    )

    st.divider()

    sentiment_counts = (
        filtered_df["sentiment"]
        .replace("", pd.NA)
        .dropna()
        .value_counts()
    )

    if not sentiment_counts.empty:

        st.subheader("Customer Sentiment Distribution")

        col1, col2 = st.columns(2)

        with col1:

            st.bar_chart(
                sentiment_counts.rename_axis("Sentiment").to_frame("Tickets")
            )

        with col2:

            st.dataframe(
                sentiment_counts.rename_axis("Sentiment")
                .reset_index(name="Tickets"),
                width="stretch",
                hide_index=True
            )

    else:

        st.info("Sentiment information is not available.")

    st.divider()

    st.subheader("Sample Processed Tickets")

    if "processed_text" in filtered_df.columns:

        st.dataframe(
            filtered_df[
                [
                    "ticket_subject",
                    "processed_text",
                    "cluster"
                ]
            ].head(20),
            width="stretch",
            hide_index=True
        )


# =========================================================
# TAB 4: RESPONSE ASSISTANT
# =========================================================

with response_tab:

    st.markdown(
        '<div class="section-title">Customer Support Response Assistant</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Review and edit suggested replies before approval. "
        "This application does not automatically send messages."
    )

    if not response_available:

        st.warning(
            "Response Assistant is unavailable. "
            "Run Notebook 07 and check the response suggestions CSV."
        )

    else:

        response_tickets = filtered_df[
            filtered_df["suggested_response"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        ].copy()

        if response_tickets.empty:

            st.info(
                "No response suggestions are available for the selected filters."
            )

        else:

            st.metric(
                "Tickets with Draft Suggestions",
                f"{len(response_tickets):,}"
            )

            query = st.text_input(
                "Find a ticket by ID, subject or description",
                placeholder="Search tickets...",
                key="response_ticket_search"
            )

            if query.strip():

                response_tickets = response_tickets[
                    response_tickets["ticket_id"].astype(str).str.contains(
                        query,
                        case=False,
                        na=False
                    )
                    |
                    response_tickets["ticket_subject"].fillna("").str.contains(
                        query,
                        case=False,
                        na=False
                    )
                    |
                    response_tickets["ticket_description"].fillna("").str.contains(
                        query,
                        case=False,
                        na=False
                    )
                ]

            if response_tickets.empty:

                st.info("No matching tickets. Try another search.")

            else:

                selected_id = st.selectbox(
                    "Select ticket for response review",
                    response_tickets["ticket_id"].dropna().unique(),
                    key="response_ticket_selector"
                )

                row = response_tickets[
                    response_tickets["ticket_id"] == selected_id
                ].iloc[0]

                left, right = st.columns(2)

                with left:

                    st.markdown("#### Customer Ticket")

                    st.write("**Subject:**", row["ticket_subject"])

                    st.write("**Description:**")

                    st.write(row["ticket_description"])

                    st.write("**Original Ticket Type:**", row["ticket_type"])

                    st.write("**Priority:**", row["ticket_priority"])

                    sentiment = row.get("sentiment", "")

                    if pd.notna(sentiment) and str(sentiment).strip():
                        st.write("**Sentiment:**", sentiment)
                    else:
                        st.write("**Sentiment:** Not available")

                with right:

                    st.markdown("#### Suggested Analysis")

                    issue = row.get("identified_issue", "Needs Review")

                    if pd.isna(issue):
                        issue = "Needs Review"

                    st.write("**Detected Issue:**", issue)

                    if str(issue) == "Needs Review":

                        st.warning(
                            "Issue unclear. Review the ticket and "
                            "clarification draft carefully."
                        )

                    else:

                        st.info(
                            "Keyword-based category detected. "
                            "Verify it against the original ticket."
                        )

                    ticket_key = str(selected_id)

                    approvals = st.session_state.setdefault(
                        "approved_responses", {}
                    )

                    previous = approvals.get(ticket_key, {})

                    initial_text = previous.get(
                        "text",
                        str(row["suggested_response"])
                    )

                    with st.form(key=f"review_form_{ticket_key}"):

                        edited_response = st.text_area(
                            "Edit Suggested Response",
                            value=initial_text,
                            height=260
                        )

                        approve = st.form_submit_button(
                            "Approve Reviewed Response",
                            type="primary",
                            width="stretch"
                        )

                    if approve:

                        if not edited_response.strip():

                            st.error("The response cannot be empty.")

                        else:

                            approvals[ticket_key] = {
                                "ticket_id": selected_id,
                                "text": edited_response.strip(),
                                "status": "Approved",
                                "issue": str(issue)
                            }

                            st.success(
                                "Approved in this app session. "
                                "No message has been sent."
                            )

                    if ticket_key in approvals:

                        st.success("Current Status: Approved")

                    else:

                        st.warning("Current Status: Needs Human Review")

            # Export approved responses

            approvals = st.session_state.get(
                "approved_responses", {}
            )

            if approvals:

                export_df = pd.DataFrame(
                    list(approvals.values())
                )

                st.divider()

                st.subheader("Approved Responses in This Session")

                st.dataframe(
                    export_df,
                    width="stretch",
                    hide_index=True
                )

                st.download_button(
                    "Download Approved Responses (CSV)",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name="approved_customer_support_responses.csv",
                    mime="text/csv"
                )

            else:

                st.caption(
                    "Approvals are kept only in the current Streamlit session. "
                    "Download them before restarting the app."
                )


# =========================================================
# 10. FOOTER
# =========================================================

st.divider()

st.markdown("""
**AI-Powered Customer Support Intelligence**

Built using Python | NLP | Machine Learning | Power BI | Streamlit
""")
