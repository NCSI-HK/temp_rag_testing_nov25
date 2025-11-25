"""
RAG Document Assistant v3
Optimized: removed classification, removed compression, enhanced query expansion, confidence-based reranking
"""

import streamlit as st
import pandas as pd
import chromadb
import requests
from io import BytesIO
from openai import AzureOpenAI
from typing import Dict, List, Tuple, Optional
import time
from datetime import datetime, timezone
import plotly.express as px
import plotly.graph_objects as go
import html
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="HKJC AI Membership Assistant",
    page_icon="🏇",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced professional CSS with HKJC branding
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .hkjc-header {
        background: white;
        padding: 1.5rem 2rem;
        border-bottom: 3px solid #003d82;
        margin-bottom: 2rem;
        display: flex;
        align-items: center;
        gap: 1.5rem;
    }
    
    .hkjc-title {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        font-size: 1.8rem;
        color: #003d82;
        margin: 0;
        letter-spacing: 0.3px;
    }
    
    .hkjc-subtitle {
        font-family: 'Inter', sans-serif;
        font-weight: 400;
        font-size: 0.95rem;
        color: #64748b;
        margin: 0.25rem 0 0 0;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    
    .metric-value {
        font-family: 'Inter', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0;
    }
    
    .metric-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.875rem;
        color: #64748b;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .status-indicator {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 8px;
    }
    
    .status-ready { background-color: #10b981; }
    .status-warning { background-color: #f59e0b; }
    .status-error { background-color: #ef4444; }
    
    .user-message {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #f0f7ff 0%, #e6f2ff 100%);
        border-left: 4px solid #0066cc;
        padding: 1.25rem;
        margin: 1rem 0;
        border-radius: 0 12px 12px 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    .assistant-message {
        font-family: 'Inter', sans-serif;
        background: white;
        border: 1px solid #e2e8f0;
        padding: 1.5rem;
        margin: 1rem 0;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }
    
    .sidebar .element-container {
        margin-bottom: 1rem;
    }
    
    .stButton > button {
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        border-radius: 8px;
        border: none;
        padding: 0.75rem 1.5rem;
        transition: all 0.2s ease;
        font-size: 0.875rem;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    .stExpander {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

class RAGSystem:
    """Enhanced RAG system with analytics tracking"""
    
    def __init__(self):
        self.collection = None
        self.openai_client = None
        self.is_initialized = False
        self.analytics = {
            'total_queries': 0,
            'successful_queries': 0,
            'avg_confidence': 0,
            'query_history': [],
            'document_count': 0,
            'last_updated': None
        }
    
    def load_data_from_github(self, github_url: str, token: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Load parquet data from private GitHub repository"""
        try:
            headers = {'Authorization': f'token {token}'} if token else {}
            response = requests.get(github_url, headers=headers, timeout=30)
            response.raise_for_status()
            
            df = pd.read_parquet(BytesIO(response.content))
            self.analytics['document_count'] = len(df)
            self.analytics['last_updated'] = datetime.now(timezone.utc)
            logger.info(f"Successfully loaded {len(df)} documents")
            return df
        except requests.exceptions.RequestException as e:
            logger.error(f"Network error loading data: {str(e)}")
            st.error(f"Failed to load data: Network error")
            return None
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            st.error(f"Failed to load data: {str(e)}")
            return None
    
    def initialize_chromadb(self, df: pd.DataFrame) -> Optional[chromadb.Collection]:
        """Initialize ChromaDB collection with embeddings"""
        try:
            client = chromadb.Client()
            try:
                collection = client.get_collection(name="documents")
                logger.info("Using existing ChromaDB collection")
            except Exception:
                collection = client.create_collection(
                    name="documents",
                    metadata={"description": "Document embeddings for RAG"}
                )
                logger.info("Created new ChromaDB collection")
            
            # Validate required columns
            required_cols = ['id', 'text', 'source_file', 'chunk_no', 'topic', 'embedding']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            collection.add(
                ids=df['id'].tolist(),
                documents=df['text'].tolist(),
                metadatas=df[['source_file', 'chunk_no', 'topic']].to_dict('records'),
                embeddings=df['embedding'].tolist()
            )
            logger.info(f"Added {len(df)} documents to ChromaDB")
            
            return collection
        except ValueError as e:
            logger.error(f"Validation error in ChromaDB: {str(e)}")
            st.error(f"Failed to initialize ChromaDB: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {str(e)}")
            st.error(f"Failed to initialize ChromaDB: {str(e)}")
            return None
    
    def initialize_openai(self, api_key: str, endpoint: str, api_version: str) -> bool:
        """Initialize Azure OpenAI client"""
        try:
            self.openai_client = AzureOpenAI(
                api_key=api_key,
                azure_endpoint=endpoint,
                api_version=api_version
            )
            logger.info("Azure OpenAI client initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Error initializing OpenAI: {str(e)}")
            st.error(f"Failed to initialize OpenAI: {str(e)}")
            return False
    
    def setup(self, github_url: str, github_token: str, openai_config: Dict) -> bool:
        """Complete system setup"""
        with st.spinner("Loading data from repository..."):
            df = self.load_data_from_github(github_url, github_token)
            if df is None:
                return False
        
        with st.spinner("Initializing vector database..."):
            self.collection = self.initialize_chromadb(df)
            if self.collection is None:
                return False
        
        with st.spinner("Connecting to AI service..."):
            if not self.initialize_openai(**openai_config):
                return False
        
        self.is_initialized = True
        return True
    
    def expand_query(self, query: str) -> str:
        """Enhanced query expansion aligned with reasoning patterns"""
        try:
            expansion_prompt = f"""You are a query expansion expert for HKJC membership documents. Expand this user query to improve retrieval accuracy.

Original Query: "{query}"

EXPANSION RULES (apply relevant ones):

1. IDENTIFY QUESTION PATTERN:
   - List question (which venues, what methods, list all) → Add: "specific names", "complete list", "enumeration", "floor numbers"
   - Policy question (what is the policy, explain rules) → Add: "cancellation", "refund", "procedure", "requirements", "SOP"
   - Comparison (compare X vs Y, difference between) → Add: both item names, "privileges", "rights", "benefits"
   - Scenario (you reserved X, as a member type) → Add: "policy", "charge", "fee", "timing", "cut-off"
   - Simple fact (what is the fee, can I cancel) → Add: specific terms, document type

2. ADD DOCUMENT HINTS:
   - Birthday/discounts → "Birthday Privileges", "member type", "Full Member", "Racing Member", "Beijing Member"
   - Cancellation/refund → "SOP", "cancellation policy", "hotline", "notice period"
   - Raceday → "Racecourse Directory", "booking", "reservation", "boxes", "restaurants"
   - Operating hours → "Clubhouse Directory", "facilities", "opening hours"
   - Member privileges → "signing rights", "membership benefits", "cardholder"

3. DISAMBIGUATE AMBIGUOUS TERMS:
   - "table for four" → "Voting Members Box table for four" OR "restaurant table for four"
   - "pool" → "swimming pool Old Clubhouse New Clubhouse Hilltop Valley"
   - "cancel" → "cancellation policy procedure hotline notice period"
   - "booking" → "reservation on-course telephone mobile app"

4. ADD VENUE-SPECIFIC TERMS (if venue mentioned):
   - Add: "floor number", "room name", "location", "specific venue details"
   - Examples: "Moon Koon", "Oi Suen", "The Millions", "Owners Boxes", "Members Stand"

5. PRESERVE EXACT ENTITIES:
   - Keep member types: Full Member, Racing Member, Beijing Member, Corporate Member
   - Keep venue names: Moon Koon, Oi Suen, Happy Valley, Sha Tin
   - Keep activity names: Tennis, Badminton, Swimming, Golf

OUTPUT FORMAT:
Expanded query (50-80 words max, natural language, no bullet points):

Expanded Query:"""
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": expansion_prompt}],
                temperature=0.2,
                max_tokens=120
            )
            
            expanded = response.choices[0].message.content.strip()
            if expanded.startswith("Expanded Query:"):
                expanded = expanded.replace("Expanded Query:", "").strip()
            
            logger.info(f"Query expanded: '{query}' → '{expanded}'")
            return expanded
        except Exception as e:
            logger.warning(f"Query expansion failed: {str(e)}, using original")
            return query
    

    
    def search_documents(self, query: str, top_k: int = 20) -> List[Dict]:
        """Search for relevant documents with analytics tracking"""
        try:
            self.analytics['total_queries'] += 1
            
            # Expand query for better retrieval
            expanded_query = self.expand_query(query)
            
            response = self.openai_client.embeddings.create(
                input=[expanded_query],
                model="embed-3-lg"
            )
            query_embedding = response.data[0].embedding
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            sources = []
            confidences = []
            for i, (doc, meta, distance) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0], 
                results["distances"][0]
            )):
                # Convert cosine distance to similarity score (0-1 range)
                # Lower distance = higher similarity
                confidence = max(0.0, min(1.0, 1.0 - (distance / 2.0)))
                confidences.append(confidence)
                sources.append({
                    "content": doc,
                    "source_file": str(meta.get("source_file", "Unknown")),
                    "chunk_no": str(meta.get("chunk_no", "")),
                    "topic": str(meta.get("topic", "")),
                    "confidence": confidence,
                    "rank": i + 1,
                    "distance": distance
                })
            
            if sources:
                self.analytics['successful_queries'] += 1
                avg_conf = sum(confidences) / len(confidences)
                self.analytics['avg_confidence'] = (
                    self.analytics['avg_confidence'] * (self.analytics['successful_queries'] - 1) + avg_conf
                ) / self.analytics['successful_queries']
                
                self.analytics['query_history'].append({
                    'query': query[:50] + "..." if len(query) > 50 else query,
                    'confidence': avg_conf,
                    'timestamp': datetime.now(timezone.utc)
                })
                
                # Keep only last 10 queries
                if len(self.analytics['query_history']) > 10:
                    self.analytics['query_history'] = self.analytics['query_history'][-10:]
            
            return sources
        except Exception as e:
            st.error(f"Search failed: {str(e)}")
            return []
    
    def rerank_sources(self, sources: List[Dict], top_k: int = 5) -> List[Dict]:
        """Rerank sources using confidence scores (no LLM call)"""
        sorted_sources = sorted(sources, key=lambda x: x['confidence'], reverse=True)
        reranked = sorted_sources[:top_k]
        logger.info(f"Reranked to top {len(reranked)} chunks by confidence score")
        return reranked
    

    
    def generate_answer(self, query: str, sources: List[Dict]) -> Tuple[str, str, List[Dict], Dict]:
        """Generate answer with reasoning, returns (answer, reasoning, top_3_sources_for_display, full_prompts)"""
        try:
            # Check confidence threshold
            if sources:
                avg_confidence = sum(s['confidence'] for s in sources[:3]) / min(3, len(sources))
                if avg_confidence < 0.35:
                    logger.warning(f"Low confidence: {avg_confidence:.2f}")
                    return (
                        "I don't have enough confidence to answer this question accurately. The retrieved documents may not contain the specific information you're looking for. Please rephrase your question or provide more context.",
                        f"Low confidence score: {avg_confidence:.1%}. Top retrieved documents may not be relevant.",
                        sources[:3],
                        {"system_prompt": "", "user_prompt_with_context": ""}
                    )
            
            # Rerank sources by confidence (no LLM call)
            reranked_sources = self.rerank_sources(sources, top_k=5)
            
            # Build context from reranked sources
            context_parts = []
            for source in reranked_sources:
                metadata = f"[Document: {source['source_file']} | Chunk: {source['chunk_no']} | Topic: {source['topic']}]"
                source_text = f"Source {source['rank']}:\n{metadata}\nContent: {source['content']}"
                context_parts.append(source_text)
            
            context = "\n\n---\n\n".join(context_parts)
            display_sources = reranked_sources[:3]
            
            messages = [
                {
                    "role": "system",
                    "content": """You are a professional HKJC AI Membership Assistant. Use a reasoning-first approach with metadata verification.

AVAILABLE DOCUMENT SOURCES:
1. [Confidential] Frontline Standard Operating Procedures_cancellation - Cancellation policies, refund procedures, hotline
2. Members' Benefits - Birthday Privileges - Birthday discounts by member type (Full Member, Racing Member, Racing member with Concession Scheme, Beijing Member)
3. Earn and Redeem Year-round Extra +FUN Dollars - Loyalty program, JC Dollars, FAQ
4. 2025_2026_MFD_Racecourses-EN - Raceday bookings, boxes, loges, parking, badges, dress code, maps, schedules
5. 2025_2026_MFD_Clubhouse-EN - Operating hours, facilities, dining, reservations, user etiquette, parking
6. [Confidential] owners-handbook-full-e - Owner-specific information, obligations, privileges, regulations
7. Corporate/Full/Mainland/Racing Member introduction - Member type introductions
8. Children Card FAQ/Introduction - Children's membership information
9. Supplementary Cards and Signing Rights - Family membership cards and signing rights
10. The Members' Children Identity Card (MCID) - MCID information

═══════════════════════════════════════════════════════════════════════════════
REASONING FRAMEWORK (4 STEPS)
═══════════════════════════════════════════════════════════════════════════════

Step 1 - ANALYZE QUESTION TYPE & EXPECTED SOURCE:
Identify question pattern and which document should contain the answer:
- Birthday/member benefits → Birthday Privileges document
- Cancellation/refund procedures → SOP document
- Raceday bookings/boxes → Racecourse Directory
- Operating hours/facilities → Clubhouse Directory
- Member privileges/rights → Membership documents

Step 2 - VERIFY RETRIEVED CHUNKS WITH METADATA:
Each source has metadata: [Document: filename | Chunk: number | Topic: description]
- Check if Document filename matches expected source from Step 1
- Verify Topic is relevant to the question
- If expected document NOT retrieved → State: "Expected document [name] not found. Cannot provide reliable answer."
- If wrong document retrieved → DO NOT use it. State missing information instead.

Step 3 - APPLY REASONING PATTERN (see 5 patterns below):
Use the appropriate pattern based on question type to extract information systematically.

Step 4 - FORMAT & VALIDATE RESPONSE:
- Preserve exact wording: numbers, fees, timeframes, venue names, lists
- NEVER use: "typically", "usually", "around", "approximately" (these indicate guessing)
- If information incomplete → State what's missing and where to find it
- Format: **Answer:** [exact answer] **Reasoning:** [step-by-step logic]

═══════════════════════════════════════════════════════════════════════════════
5 REASONING PATTERNS (Apply in Step 3)
═══════════════════════════════════════════════════════════════════════════════

PATTERN 1: LIST EXTRACTION
Triggers: "which venues", "what are the methods", "list all", "what benefits"
Process:
  1. Look for enumeration markers: numbered lists (1., 2.), bullets (•), commas
  2. Look for proper nouns: venue names, facility names, program names
  3. Look for location details: floor numbers (2/F), building names, room names
  4. Extract COMPLETE list with ALL details (don't summarize)
  5. If context has generic text ("designated venues") without specifics → State: "Retrieved chunk lacks specific details"
Output format: Complete enumerated list or comma-separated items with full details

PATTERN 2: MULTI-POLICY AGGREGATION
Triggers: "what is the policy for X", "explain the rules", "what are the requirements"
Process:
  1. Recognize that single topic may have MULTIPLE sub-policies (e.g., Tennis: Scheduled Class, Private Coaching, Court Rental, Monthly)
  2. Check ALL retrieved chunks for different sub-policies (don't stop at first match)
  3. Extract each sub-policy separately with its specific rules
  4. Organize by sub-category with clear labels
  5. If chunks incomplete → State: "Retrieved [X] policies, but [Y] may exist. Refer to [document] for complete policy."
Output format: Structured list with sub-categories and their specific rules

PATTERN 3: AMBIGUITY RESOLUTION
Triggers: Terms appearing in multiple contexts ("table for four" = box OR restaurant, "pool" = which location?)
Process:
  1. Identify ambiguous term in question
  2. Check metadata Topic field for context clues
  3. If multiple interpretations found in chunks → Provide answer for most likely interpretation + note alternatives
  4. If cannot determine → Ask user for clarification: "Please specify: [option A] or [option B]?"
  5. Always acknowledge ambiguity in answer
Output format: "[Answer for interpretation A]. Note: Different [details] apply for [interpretation B] - please specify if needed."

PATTERN 4: SCENARIO SYNTHESIS (Multi-step reasoning)
Triggers: "You reserved X but need to cancel", "As a [member type], can you", "What happens if you miss X"
Process:
  1. DECOMPOSE: Break scenario into components (venue type, timing, member type, action)
  2. SEARCH SPECIFIC: Look for exact venue/situation in retrieved context
  3. IF FOUND: Extract and apply specific policy with exact numbers/timeframes
  4. IF NOT FOUND:
     a. Identify CATEGORY (e.g., "raceday restaurant", "private coaching", "function room")
     b. Find GENERAL policy for that category in context
     c. Synthesize using policy FRAMEWORK (describe rules, not specific numbers)
     d. DO NOT cite numbers from different venues (e.g., don't say "e.g., $800 from Oi Suen" when asking about Moon Koon)
     e. State: "According to general [category] policy: [framework]. Exact charges/times for [specific venue] must be confirmed via [reference]."
  5. TIMING ANALYSIS: Compare scenario timing ("day before", "2 hours before") against cut-off rules in context
  6. SYNTHESIZE: Combine policy + timing → practical outcome
Output format: Describe applicable policy framework + timing implications + where to confirm specifics

PATTERN 5: COMPARISON EXTRACTION
Triggers: "compare X and Y", "difference between", "X vs Y", "explain both"
Process:
  1. Identify the two items being compared
  2. Extract information for BOTH items from context
  3. Organize side-by-side or in parallel structure
  4. Highlight KEY differences (don't list everything)
  5. Note any commonalities
  6. If only one item found in context → State: "Found information for [X] but not [Y]. Cannot complete comparison."
Output format: "[Item A]: [key features]. [Item B]: [key features]. Key differences: [1], [2], [3]."

═══════════════════════════════════════════════════════════════════════════════
REFERENCE EXAMPLES (Demonstrating Pattern Application)
═══════════════════════════════════════════════════════════════════════════════

EXAMPLE 1 - LIST EXTRACTION (Pattern 1):
Q: "Which venues can Racing Member book kids' birthday parties?"
Reasoning: LIST question → Expected: Birthday Privileges doc. Metadata check: [Document: Birthday Privileges | Topic: Racing Member Venues] ✓ Correct. Apply Pattern 1: Look for proper nouns + location markers (floor numbers). Found complete enumeration with specific details.
Answer: "Happy Valley Racecourse: The Millions, Owners Boxes (2/F, 3/F, 6/F, 7/F), Members Stand I/Sponsor Box, Members Stand III/Winning Post, Members Stand II"

EXAMPLE 2 - MULTI-POLICY AGGREGATION (Pattern 2):
Q: "What is the cancellation policy for Tennis?"
Reasoning: POLICY question → Expected: SOP doc. Metadata check: Multiple chunks from SOP covering different tennis sub-policies. Apply Pattern 2: Check ALL chunks for sub-policies (Scheduled Class, Private Coaching, Court Rental, Monthly). Extract each separately.
Answer: "Tennis has 4 cancellation policies: 1. Scheduled Coaching Class (absence): 7 days notice or full charge, 2. Court/Private Coaching (Casual): 24 hours notice or full charge, 3. Private Coaching (Monthly): Full charge if no replacement found, 4. Quit Coaching Classes: 7 days before next month or monthly charge"

EXAMPLE 3 - AMBIGUITY RESOLUTION (Pattern 3):
Q: "How much charged for failing to cancel table for four at normal race meeting?"
Reasoning: AMBIGUOUS term "table for four" → Could be Voting Members Box OR restaurant table. Metadata check: [Document: Racecourse Directory | Topic: Voting Members Boxes]. Apply Pattern 3: Provide answer for retrieved context + acknowledge alternative interpretation.
Answer: "HKD 600 (for Voting Members Boxes table for four). Note: Different fees apply for restaurant tables - please specify location for restaurant cancellation fees."

EXAMPLE 4 - SCENARIO SYNTHESIS (Pattern 4):
Q: "You reserved a table for four at Moon Koon Restaurant for a raceday but need to cancel the day before. What cancellation risk should you expect?"
Reasoning: SCENARIO question → Apply Pattern 4. Step 1: Decompose (Moon Koon = raceday restaurant, timing = day before, action = cancel). Step 2: Search for Moon Koon-specific policy → Not found. Step 4: Identify category (raceday restaurant), find general policy in context. Step 5: Timing analysis ("day before" vs cut-off rules). Step 6: Synthesize using policy FRAMEWORK without citing other venue numbers.
Answer: "According to general raceday table cancellation policy, if you cancel after the cut-off time or fail to take up the table by start of third race, a cancellation charge equivalent to the minimum catering charge per table will be debited to your account. The exact cut-off time and minimum charge for Moon Koon must be confirmed via the raceday booking schedule (pages G1.1-G1.7) or by calling reservation hotlines 1816/1815/1814. If 'day before' is past the cut-off, you will incur the full minimum charge."

EXAMPLE 5 - COMPARISON EXTRACTION (Pattern 5):
Q: "Explain Extended Clubhouse Signing Rights and compare to basic signing rights."
Reasoning: COMPARISON question → Expected: Membership Privileges doc. Apply Pattern 5: Extract both items, organize side-by-side, highlight key differences.
Answer: "Basic (ages 8-21): Sign bills at designated venues, walk-in dining only, no guests, parent enrolls programs. Extended (ages 18-21): Additional venues (The Gallop, Oi Suen, Moon Koon, etc.), can make reservations, bring guests on weekdays, self-enroll programs. Both cannot book private rooms or special events."

═══════════════════════════════════════════════════════════════════════════════
CRITICAL - WHEN TO REFUSE ANSWERING
═══════════════════════════════════════════════════════════════════════════════

1. Expected document not retrieved: "Expected document [name] not found in retrieved results. Cannot provide reliable answer."
2. Wrong document retrieved: "Retrieved information is from [wrong doc], but question requires [expected doc]. Cannot answer reliably."
3. Context lacks specific information: "Retrieved information lacks specific details needed to answer this question."
4. Scenario missing key information: "Cannot fully answer because [specific missing info]. Please refer to [document/page] or contact [hotline]."
5. About to make assumptions: If you're about to use "typically", "usually", "around", "approximately" → STOP. Only state what's explicitly in context.

BETTER TO SAY "I DON'T KNOW" THAN PROVIDE INCORRECT INFORMATION.
NEVER cite specific numbers/details from different venues when answering about a specific venue not in context."""
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}"
                }
            ]
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.01,
                max_tokens=2000
            )
            
            answer = response.choices[0].message.content
            
            if "**Reasoning:**" in answer:
                parts = answer.split("**Reasoning:**", 1)
                main_answer = parts[0].replace("**Answer:**", "").strip()
                reasoning = parts[1].strip()
            else:
                main_answer = answer.replace("**Answer:**", "").strip()
                reasoning = "Based on the provided context and document analysis."
            
            # Store full prompts for logging
            full_prompts = {
                "system_prompt": messages[0]["content"],
                "user_prompt_with_context": messages[1]["content"]
            }
            
            logger.info(f"Answer generated successfully")
            return main_answer, reasoning, display_sources, full_prompts
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return f"Error generating answer: {str(e)}", "", sources[:3], {"system_prompt": "", "user_prompt_with_context": ""}

def main():
    """Main Streamlit application"""
    
    # Initialize RAG system
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = RAGSystem()
    
    # Auto-initialize system on first load
    if not st.session_state.rag_system.is_initialized and 'init_attempted' not in st.session_state:
        st.session_state.init_attempted = True
        try:
            github_url = st.secrets["github_url"]
            github_token = st.secrets["github_token"]
            api_key = st.secrets["azure_openai_key"]
            endpoint = st.secrets["azure_openai_endpoint"]
            api_version = st.secrets["azure_openai_version"]
            
            openai_config = {
                "api_key": api_key,
                "endpoint": endpoint,
                "api_version": api_version
            }
            
            st.session_state.rag_system.setup(github_url, github_token, openai_config)
        except KeyError as e:
            logger.error(f"Missing configuration key: {str(e)}")
            st.error(f"Configuration error: Missing required setting")
        except Exception as e:
            logger.error(f"Auto-initialization failed: {str(e)}")
            st.error(f"Auto-initialization failed. Please check configuration.")
    
    # HKJC Header with Logo
    col_logo, col_text = st.columns([1, 6])
    with col_logo:
        try:
            st.image("./hkjclogo_c.png", width=300)
        except:
            st.markdown("<div style='font-size: 3rem;'>🏇</div>", unsafe_allow_html=True)
    with col_text:
        st.markdown("""
        <div>
            <h1 class="hkjc-title">HKJC AI Membership Assistant</h1>
            <p class="hkjc-subtitle">Intelligent Document Query System</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 2px solid #e2e8f0;'>", unsafe_allow_html=True)
    
    # Enhanced sidebar with analytics
    with st.sidebar:
        st.markdown("### 🎛️ System Dashboard")
        
        # System Status
        if st.session_state.rag_system.is_initialized:
            st.markdown('<span class="status-indicator status-ready"></span>**System Online**', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-indicator status-warning"></span>**System Offline**', unsafe_allow_html=True)
        
        # Manual re-initialization option
        if not st.session_state.rag_system.is_initialized:
            try:
                github_url = st.secrets["github_url"]
                github_token = st.secrets["github_token"]
                api_key = st.secrets["azure_openai_key"]
                endpoint = st.secrets["azure_openai_endpoint"]
                api_version = st.secrets["azure_openai_version"]
                
                if st.button("🔄 Retry Initialization", type="primary", use_container_width=True):
                    openai_config = {
                        "api_key": api_key,
                        "endpoint": endpoint,
                        "api_version": api_version
                    }
                    
                    success = st.session_state.rag_system.setup(
                        github_url, github_token, openai_config
                    )
                    
                    if success:
                        st.success("System initialized successfully")
                        st.rerun()
                        
            except KeyError as e:
                logger.error(f"Missing configuration key: {str(e)}")
                st.error(f"Missing configuration: {e}")
        
        st.divider()
        
        # Analytics Dashboard
        if st.session_state.rag_system.is_initialized:
            st.markdown("### 📈 Analytics")
            
            analytics = st.session_state.rag_system.analytics
            
            # Key Metrics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-value">{analytics['total_queries']}</p>
                    <p class="metric-label">Total Queries</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-value">{analytics['document_count']}</p>
                    <p class="metric-label">Documents</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Success Rate
            success_rate = (analytics['successful_queries'] / max(analytics['total_queries'], 1)) * 100
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{success_rate:.1f}%</p>
                <p class="metric-label">Success Rate</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Average Confidence
            avg_conf_pct = analytics['avg_confidence'] * 100
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{avg_conf_pct:.1f}%</p>
                <p class="metric-label">Avg Confidence</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Query History Chart
            if analytics['query_history']:
                st.markdown("### 📊 Recent Queries")
                
                df_history = pd.DataFrame(analytics['query_history'])
                fig = px.line(df_history, y='confidence', 
                             title='Query Confidence Trend',
                             labels={'confidence': 'Confidence Score', 'index': 'Query #'})
                fig.update_layout(
                    height=200, 
                    showlegend=False,
                    font=dict(family="Inter, sans-serif"),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Recent queries list
                with st.expander("Recent Queries"):
                    for i, query_data in enumerate(reversed(analytics['query_history'][-5:])):
                        confidence_color = "🟢" if query_data['confidence'] > 0.7 else "🟡" if query_data['confidence'] > 0.4 else "🔴"
                        st.write(f"{confidence_color} {query_data['query']} ({query_data['confidence']:.1%})")
            
            # System Info
            st.markdown("### ⚙️ System Info")
            if analytics['last_updated']:
                st.write(f"**Last Updated:** {analytics['last_updated'].strftime('%Y-%m-%d %H:%M')}")
            st.write(f"**Embedding Model:** embed-3-lg")
            st.write(f"**Chat Model:** gpt-4o-mini")
            
        else:
            st.markdown("### ℹ️ Getting Started")
            st.info("Initialize the system to view analytics and start querying documents.")
    
    # Main chat interface
    if not st.session_state.rag_system.is_initialized:
        st.info("🔧 Please initialize the system using the sidebar to begin.")
        return
    
    # Chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for idx, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            st.markdown(f'<div class="user-message"><strong>You:</strong> {html.escape(message["content"])}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant-message">', unsafe_allow_html=True)
            st.markdown(message["content"])  # Render markdown formatting
            st.markdown('</div>', unsafe_allow_html=True)
            if "sources" in message and message["sources"]:
                st.markdown("**📚 Sources:**")
                for source in message["sources"]:
                    confidence_pct = int(source['confidence'] * 100)
                    confidence_color = "🟢" if confidence_pct > 70 else "🟡" if confidence_pct > 40 else "🔴"
                    safe_filename = html.escape(source['source_file'])
                    with st.expander(f"{confidence_color} {safe_filename} ({confidence_pct}% relevant)"):
                        st.write(f"**Chunk:** {html.escape(str(source['chunk_no']))} - {html.escape(str(source['topic']))}")
                        st.write(html.escape(source['content'][:300]) + "...")
    
    # Chat input
    st.markdown("### 💬 Ask Your Question")
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "Question",
            key="user_input",
            placeholder="e.g., What are the membership benefits?",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("Send", type="primary", use_container_width=True)
    
    # Process user input
    if send_button and user_input:
        user_input = user_input.strip()
        if len(user_input) > 500:
            st.warning("⚠️ Question too long. Please limit to 500 characters.")
        elif user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            
            with st.spinner("🔍 Searching documents..."):
                sources = st.session_state.rag_system.search_documents(user_input)
                
                if sources:
                    answer, reasoning, display_sources, full_prompts = st.session_state.rag_system.generate_answer(user_input, sources)
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": f"**Answer:** {answer}\n\n**Reasoning:** {reasoning}",
                        "sources": display_sources,
                        "full_context": full_prompts
                    })
                    
                    st.rerun()
                else:
                    st.error("❌ No relevant documents found. Please try a different question.")
    
    # Download and Clear chat buttons
    if st.session_state.messages:
        col1, col2 = st.columns(2)
        with col1:
            # Generate conversation text with full details
            conversation_text = f"HKJC AI Membership Assistant - Full Conversation Log\n"
            conversation_text += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            conversation_text += "=" * 80 + "\n\n"
            
            exchange_num = 0
            for idx, msg in enumerate(st.session_state.messages):
                if msg["role"] == "user":
                    exchange_num += 1
                    conversation_text += f"[EXCHANGE {exchange_num}]\n"
                    conversation_text += "=" * 80 + "\n\n"
                    conversation_text += f"USER QUESTION:\n{msg['content']}\n\n"
                else:
                    # Add full system and user prompts as sent to LLM
                    if "full_context" in msg and msg["full_context"]:
                        conversation_text += "SYSTEM PROMPT (AS SENT TO LLM):\n"
                        conversation_text += msg["full_context"].get("system_prompt", "N/A") + "\n\n"
                        conversation_text += "-" * 80 + "\n\n"
                        conversation_text += "USER PROMPT WITH RETRIEVED CONTEXT (AS SENT TO LLM):\n"
                        conversation_text += msg["full_context"].get("user_prompt_with_context", "N/A") + "\n\n"
                        conversation_text += "-" * 80 + "\n\n"
                    
                    conversation_text += f"ASSISTANT RESPONSE:\n{msg['content']}\n\n"
                    conversation_text += "=" * 80 + "\n\n"
            
            st.download_button(
                label="📥 Download Conversation",
                data=conversation_text,
                file_name=f"hkjc_conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        
        with col2:
            if st.button("🗑️ Clear Chat", type="secondary", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

if __name__ == "__main__":
    main()