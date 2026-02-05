import pandas as pd
import numpy as np

# 1. Caricamento Dati
data = [
    {"order_id": 1, "customer": "Alice", "country": "Canada", "category": "Electronics",
        "price": 1200, "quantity": 1, "order_date": "2024-01-03", "rating": 5},
    {"order_id": 2, "customer": "Bob", "country": "USA", "category": "Clothing",
        "price": 80, "quantity": 3, "order_date": "2024-01-04", "rating": 4},
    {"order_id": 3, "customer": "Charlie", "country": "Canada", "category": "Electronics",
        "price": 650, "quantity": 2, "order_date": "2024-01-10", "rating": 3},
    {"order_id": 4, "customer": "Diana", "country": "UK", "category": "Home",
        "price": 300, "quantity": 1, "order_date": "2024-01-12", "rating": 5},
    {"order_id": 5, "customer": "Ethan", "country": "USA", "category": "Electronics",
        "price": 400, "quantity": 1, "order_date": "2024-01-15", "rating": 2},
    {"order_id": 6, "customer": "Alice", "country": "Canada", "category": "Clothing",
        "price": 120, "quantity": 2, "order_date": "2024-01-18", "rating": 4},
    {"order_id": 7, "customer": "Bob", "country": "USA", "category": "Home",
        "price": 200, "quantity": 1, "order_date": "2024-01-20", "rating": 3}
]

df = pd.DataFrame(data)

# 2. Ottimizzazione Immediata (Performance & Memory)
# Trasformiamo in 'category' e 'datetime' subito per risparmiare RAM
df['order_date'] = pd.to_datetime(df['order_date'])
df['country'] = df['country'].astype('category')
df['category'] = df['category'].astype('category')

# 3. Validazione Riutilizzabile (Uso di API native più veloci)


def validate_data(df, rules):
    # Usiamo una list comprehension per performance migliori
    errors = [f"Column {col} has wrong type: expected {dtype}"
              for col, dtype in rules.items()
              if not pd.api.types.is_dtype_equal(df[col].dtype, dtype)]
    return pd.DataFrame(errors, columns=["Issue"])


rules = {"price": "int64", "rating": "int64"}
log_df = validate_data(df, rules)

# 4. Aggregazione Ottimizzata
# Invece della lambda x.max() - x.min(), usiamo np.ptp (Peak-to-Peak) se possibile,
# o definiamo una funzione per chiarezza.
agg_results = df.groupby(['country', 'category'], observed=True).agg({
    'price': ['mean', 'sum'],
    'rating': lambda x: x.max() - x.min()
})

# 5. Analisi Temporale e Reshaping
df.set_index('order_date', inplace=True)
df.sort_index(inplace=True)  # Importante per il rolling su serie temporali
df['rolling_spend'] = df['price'].rolling(window=2).mean()

melted_df = df.reset_index().melt(
    id_vars=['order_id', 'customer'],
    value_vars=['price', 'quantity'],
    var_name='metric',
    value_name='val'
)

# Output Risultati
print("--- Aggregazione ---")
print(agg_results)
print("\n--- Validazione Log ---")
print(log_df)
print(
    f"\nMemory usage colonna 'country': {df['country'].memory_usage(index=False)} bytes")
