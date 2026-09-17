import os
import json
import traceback
import pandas as pd
from urllib.request import Request, urlopen
from entity_resolution_agent import EntityResolutionAgent

class AdvancedChatbotAgent:
    def __init__(self, analytics, league, player_aliases):
        self.analytics = analytics
        self.league = league
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.model = os.environ.get("OPENAI_RESEARCH_MODEL", "gpt-4o")
        self.resolver = EntityResolutionAgent(player_aliases=player_aliases)

        self.available_players = sorted(set(
            self.analytics.df["batsman"].dropna().astype(str).tolist() +
            self.analytics.df["bowler"].dropna().astype(str).tolist()
        )) if hasattr(self.analytics, "df") else []

    def get_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_player_stats",
                    "description": "Fetch a player's RECENT FORM (last 10 matches only). DO NOT use this for specific seasons, full career stats, or historical totals. For specific seasons/years, use run_pandas_query instead.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "player_name": {"type": "string", "description": "The name of the player"}
                        },
                        "required": ["player_name"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_head_to_head",
                    "description": "Fetch the matchup stats between a batsman and a bowler.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "batsman_name": {"type": "string"},
                            "bowler_name": {"type": "string"}
                        },
                        "required": ["batsman_name", "bowler_name"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_pandas_query",
                    "description": "Execute a dynamic pandas script against the loaded cricket dataset. The dataframe is available as 'df'. Use this for season-specific stats, overall totals, or complex queries. IMPORTANT: 1. Player names in 'df' are abbreviated (e.g. 'JJ Bumrah', 'V Kohli'). You MUST use the provided `resolve('Full Name')` function to get the correct dataset name before filtering `df['batsman']` or `df['bowler']`. 2. The column for runs scored by the batsman is `runs_of_bat`. 3. The column for bowler wickets is `isBowlerWk`. 4. The `season` column is a mix of types, so always use `df['season'].astype(str) == '2026'` when filtering. Assign your final answer to a variable named 'result'.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Python pandas code. Example: name = resolve('Jasprit Bumrah'); result = df[(df['bowler']==name) & (df['season'].astype(str)=='2026')]['isBowlerWk'].sum()"}
                        },
                        "required": ["code"]
                    }
                }
            }
        ]

    def _resolve(self, name):
        resolved = self.resolver.resolve_player(name, self.available_players, self.league)
        return resolved.get("resolved") or name

    def execute_tool(self, name, args):
        if name == "get_player_stats":
            resolved_name = self._resolve(args["player_name"])
            form = self.analytics.get_player_form(resolved_name)
            return {
                "widget_type": "player_card",
                "player": resolved_name,
                "data": form,
                "summary": f"Recent form for {resolved_name} (last 10 matches only): {json.dumps(form)}"
            }

        elif name == "get_head_to_head":
            bat = self._resolve(args["batsman_name"])
            bowl = self._resolve(args["bowler_name"])
            matchups = self.analytics.get_multiple_head_to_head([bowl], [bat])
            matchup = matchups[0] if matchups else {"matchup_found": False}
            return {
                "widget_type": "matchup",
                "batsman": bat,
                "bowler": bowl,
                "data": matchup,
                "summary": f"Matchup {bat} vs {bowl}: {json.dumps(matchup)}"
            }

        elif name == "run_pandas_query":
            code = args["code"]
            env = {"df": self.analytics.df, "pd": pd, "resolve": self._resolve}
            try:
                exec(code, env)
                result = env.get("result", "Error: 'result' variable not set.")
            except Exception as e:
                result = f"Error executing code: {str(e)}"
            return {
                "widget_type": "none",
                "summary": str(result)
            }

        return {"widget_type": "none", "summary": "Unknown tool."}
        
    def _call_openai(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": self.get_tools(),
            "tool_choice": "auto"
        }
        
        request = Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode('utf-8'))

    def chat(self, messages):
        system_prompt = f"""You are an elite Cricket Analytics Assistant for the Matchup Matrix application.
You are currently answering questions strictly about the '{self.league.upper()}' dataset.
CRITICAL GUARDRAIL: You must ONLY answer questions related to cricket, player statistics, matchups, and this application's features. If the user asks about anything unrelated to cricket or the app, politely decline to answer.
CRITICAL RULE ON STATS: 'get_player_stats' ONLY returns the last 10 matches. If the user asks about a SPECIFIC season (e.g. 2023), ALL-TIME totals, or specific phases (e.g. powerplay), you MUST use 'run_pandas_query' to calculate it from the dataframe.
Always be concise, professional, and use markdown formatting."""

        api_messages = [{"role": "system", "content": system_prompt}]
        for m in messages:
            api_messages.append({"role": m["role"], "content": m["content"]})

        widgets = []

        response = self._call_openai(api_messages)
        
        # We will loop up to 5 times to let the AI fix broken pandas queries or chain tools
        last_tool_error = None
        for _ in range(5):
            msg = response["choices"][0]["message"]
            
            msg_to_append = {"role": "assistant"}
            if msg.get("content"):
                msg_to_append["content"] = msg["content"]
            if msg.get("tool_calls"):
                msg_to_append["tool_calls"] = msg["tool_calls"]
                
            api_messages.append(msg_to_append)

            if not msg.get("tool_calls"):
                break
                
            for tool_call in msg["tool_calls"]:
                name = tool_call["function"]["name"]
                args = json.loads(tool_call["function"]["arguments"])
                
                if name == "run_pandas_query":
                    print(f"\n--- AI RUNNING PANDAS QUERY ---\n{args.get('code')}\n-------------------------------")
                    
                tool_result = self.execute_tool(name, args)
                
                if name == "run_pandas_query":
                    print(f"RESULT: {tool_result['summary'][:200]}...")
                    if "Error executing code" in tool_result["summary"]:
                        last_tool_error = tool_result["summary"]
                    else:
                        last_tool_error = None
                
                if tool_result.get("widget_type") != "none":
                    widgets.append({
                        "type": tool_result["widget_type"],
                        "data": tool_result.get("data"),
                        "player": tool_result.get("player"),
                        "batsman": tool_result.get("batsman"),
                        "bowler": tool_result.get("bowler")
                    })

                api_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": tool_result["summary"]
                })
            
            response = self._call_openai(api_messages)

        final_msg = response["choices"][0]["message"]
        final_text = final_msg.get("content") or ""
        if not final_text and widgets:
            final_text = "Here is the data you requested:"
        elif not final_text:
            if last_tool_error:
                final_text = f"I'm sorry, I couldn't formulate a response. The data query failed with: `{last_tool_error}`"
            else:
                final_text = "I'm sorry, I couldn't formulate a response."

        return {
            "text": final_text,
            "widgets": widgets
        }
