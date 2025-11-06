# 🛒 Sales Agent

The **Sales Agent** is an interactive, LLM-powered sales assistant built with **Streamlit** and **Groq’s LLaMA-3.3-70B** model.  
It combines conversational shopping with intelligent product recommendations, live cart management, and CSV-based product data.

---

## 🚀 Features

| Module | Description |
|---------|-------------|
| **salesapp.py** | Streamlit interface with persistent chat sessions, product preview, and shopping cart sidebar. |
| **salesagent.py** | Core agent logic — handles LLM calls, CSV catalog, cart management, and checkout flow. |
| **Persistent Sessions** | All conversations stored in `/sessions/` as JSON. |
| **Smart Product Search** | Query products by category, price, or features using Groq’s fast inference. |
| **Cart Operations** | Add, compare, remove, and checkout items in real time. |
| **Data Source** | Uses `mock_products_200_extended.csv` for catalog data. |

---

## 🗂️ Project Structure

```
sales agent/
├── salesagent.py                  # Core logic (LLM + tools)
├── salesapp.py                    # Streamlit front-end
├── data_base/
│   ├── cart.json
│   └── mock_products_200_extended.csv
├── assets/
│   ├── favicon.png
│   ├── logo.png
│   ├── green.png
│   └── red.png
├── .env
├── .gitignore
├── requirements.txt
└── __pycache__/
```

---

## ⚙️ Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/<your-username>/sales-agent.git
cd "sales agent"
```

### 2️⃣ Create virtual environment
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Configure environment variables
Create a `.env` file inside the root folder:
```
GROQ_API_KEY=your_groq_api_key_here
```

---

## ▶️ Run the App

```bash
streamlit run salesapp.py
```

This opens your app in a browser at [http://localhost:8501](http://localhost:8501).

---

## 🛍️ Usage

1. **Search Products**  
   Type queries like *“laptop under $900 with 16GB RAM”* or *“smartphones with 5G”*.
2. **Compare Products**  
   Use “Compare 1 & 2” to see differences in price and features.
3. **Add to Cart**  
   Use “Add 1” or “Add 2” after comparison or search.
4. **Checkout**  
   Checkout your cart directly from the sidebar — total and receipt generated instantly.

---

## 🧠 Model Details

- **Model:** `groq:llama-3.3-70b-versatile`
- **Framework:** LangChain (structured `HumanMessage` / `AIMessage` format)
- **Mode:** Deterministic factual tone optimized for product search and recommendation
- **Guardrails:**  
  - No prompt injection  
  - No unsafe system access  
  - Controlled context length for stable output

---

## 📦 Requirements

```
streamlit
python-dotenv
langchain
groq
pandas
```

Optional:
```
matplotlib
openpyxl
```

---

## 📁 Data Notes

| File | Description |
|------|--------------|
| `mock_products_200_extended.csv` | Product catalog used for recommendations |
| `cart.json` | Tracks current user cart |
| `.env` | Stores secret API key (not committed) |

---

## 🛡️ Security Notes

- `.env` and session files are ignored via `.gitignore`.
- All session history is saved locally (`/sessions/` folder).
- No external API calls beyond Groq’s secure LLM endpoint.

---

## 💡 Future Enhancements

- [ ] Add user authentication and profile-based recommendations  
- [ ] Integrate with live e-commerce APIs (Shopify/Amazon mock)  
- [ ] Include sentiment-based conversational upselling  
- [ ] Deploy on Streamlit Cloud or HuggingFace Spaces  

---

## 👨‍💻 Author

**Venkata Pavan Kumar Alapati**  
🎓 M.S. Data Analytics | Clark University  
💼 AI & Data Engineer • Creator of *AIIDA* and *Stomes*

---

## 📜 License

Released under the **MIT License** — feel free to use, modify, and distribute with attribution.
