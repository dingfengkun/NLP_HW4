import os


def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    schema = {}
    with open(schema_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":")
            if len(parts) == 2:
                table = parts[0].strip()
                columns = [c.strip() for c in parts[1].split(",")]
                schema[table] = columns
    return schema

def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response
    '''
    if isinstance(response, str):
        response = response.strip()
        match = re.search(r"(SELECT .*?;)", response, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return response
    elif isinstance(response, list):
        return [extract_sql_query(r) for r in response]
    else:
        return ""

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "SQL EM": sql_em,
            "Record EM": record_em,
            "Record F1": record_f1,
            "Model Error Messages": error_msgs
        }, indent=4))