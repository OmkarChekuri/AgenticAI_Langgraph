# Six ways to show a chart in an AI chat

*White paper, December 18, 2026*

When someone asks an AI assistant how a business is doing, the best answer is often a chart. This paper explains six ways to produce one, tests them with the same question and the same data, and shows why one of them should be your default.

**The short answer:** build a small set of chart components yourself, and let the AI model fill in a short form that picks one. It had the best accuracy and scalability in the tests below. Use a chart language for unusual questions, and package the same components as an MCP App when people work inside Claude or ChatGPT.

No technical background is assumed. Every term is explained where it first matters, and again in the [glossary](#glossary). The company, figures and conversations are invented. [What was actually run](#what-was-actually-run) is listed at the end.

**How much the AI model has to write to get the same chart**

Everything the model writes is a chance to be wrong.

| Way | What happens | Characters in the model's message |
|---|---|---:|
| [1 Picture](#1-your-server-sends-a-picture) | Your server sends a picture | 66 |
| [2 Code](#2-the-model-writes-the-chart-code) | The model writes a program | 398 |
| [3 Chart language](#3-the-model-writes-a-chart-description) | The model writes a chart recipe | 229 |
| [4 Component](#4-the-model-fills-in-a-short-form-for-your-own-chart) | The model fills in a form for your chart | 119 |
| [5 A2UI](#5-the-model-describes-a-whole-screen-with-a2ui) | The model describes a whole screen | 1,019 |
| [6 MCP App](#6-your-chart-appears-inside-someone-elses-assistant-with-an-mcp-app) | Your chart appears inside their assistant | 70 |

## Contents

- [The basics: what happens when you ask](#the-basics-what-happens-when-you-ask)
- The six ways
  - [1. Your server sends a picture](#1-your-server-sends-a-picture)
  - [2. The model writes the chart code](#2-the-model-writes-the-chart-code)
  - [3. The model writes a chart description](#3-the-model-writes-a-chart-description)
  - [4. The model fills in a short form for your own chart](#4-the-model-fills-in-a-short-form-for-your-own-chart)
  - [5. The model describes a whole screen, with A2UI](#5-the-model-describes-a-whole-screen-with-a2ui)
  - [6. Your chart appears inside someone else's assistant, with an MCP App](#6-your-chart-appears-inside-someone-elses-assistant-with-an-mcp-app)
- [AG-UI, A2UI and MCP: similar names, different jobs](#ag-ui-a2ui-and-mcp-similar-names-different-jobs)
- The comparison
  - [System design: what a good solution has to do](#system-design-what-a-good-solution-has-to-do)
  - [Accuracy: which mistakes reach the reader?](#accuracy-which-mistakes-reach-the-reader)
  - [Scalability: what happens on Monday morning?](#scalability-what-happens-on-monday-morning)
  - [Speed and cost: short messages win twice](#speed-and-cost-short-messages-win-twice)
  - [Security, memory and change](#security-memory-and-change)
- The conclusion
  - [The decision, and how firm it is](#the-decision-and-how-firm-it-is)
  - [Why your own component should be the default](#why-your-own-component-should-be-the-default)
  - [The recommended system](#the-recommended-system)
- [Glossary](#glossary)
- [What was actually run](#what-was-actually-run)
- [Sources](#sources)

---

## The basics: what happens when you ask

### The example business

The examples come from an invented delivery company. It has three **regions**: North, South and West. Each region runs several **depots**, the buildings its vans leave from.

Managers keep asking what each delivery costs. That figure is the **cost per delivery**: **total cost divided by number of deliveries**. Lower is better. In the code it's called `unit_cost`. Remember the word "divided", because it causes the most important mistake in this paper.

### The AI words

- **Model.** The AI itself, such as Claude or GPT. It reads text and writes text. It can't open your database or draw on your screen. It can only write something that asks for that to happen.
- **Token.** The unit a model reads and writes, roughly four characters of English. You pay per token, and more tokens take longer.
- **Tool.** An ordinary function that programmers let the model ask for, such as "get the cost per delivery for a month". The function is normal code and gives exact results.
- **Agent.** The program around the model. It passes your question on, runs the tools the model asks for, and repeats until there's an answer.
- **JSON.** A plain-text way to write down structured information, with names and values: `{"region": "South"}`. Programs use it to talk to each other.
- **Schema.** The rules for a piece of JSON: which names are allowed and what values they may have. Think of a form with labelled boxes.
- **Server and browser.** The server is the company's computer, where data lives. The browser is the program on your own device that shows the page.
- **Rendering.** Turning data or a description into something you can see. "The browser renders the chart" means the browser draws it.

### One question, step by step

Before any charts, here's a question with a one-number answer: "What did a delivery in South cost us in July?"

**How to read every diagram in this paper:** a dashed arrow is something the model wrote. A solid arrow is ordinary code.

```mermaid
sequenceDiagram
    participant Y as You
    participant A as Agent
    participant M as Model
    participant T as Tool
    Y->>A: question
    A->>M: question + tools
    M-->>A: use get_unit_cost
    A->>T: run get_unit_cost
    T->>A: exact figures
    A->>M: figures
    M-->>Y: answer
```

1. **You to agent.** You type a question. The agent, the program around the model, receives it.
2. **Agent to model.** The agent sends the model your question and a list of the tools it may ask for.

   ```text
   { "name": "get_unit_cost",
     "description": "Cost per delivery for one
       region in one month",
     "input_schema": { … } }
   ```

3. **Model to agent.** The model can't look anything up. It writes a request to use a tool.

   ```json
   { "name": "get_unit_cost",
     "input": { "region": "South", "month": "2026-07" } }
   ```

4. **Agent to tool.** The agent runs the tool. This is ordinary code reading a database.
5. **Tool to agent.** The tool divides $184,005 by 2,499 deliveries and returns the result.

   ```json
   { "unit_cost": 73.6, "cost": 184005, "deliveries": 2499 }
   ```

6. **Agent to model.** The agent shows the result to the model.
7. **Model to you.** The model writes the sentence you read: "A delivery in South cost $73.60 in July." The number came from the tool, not from the model's memory.

### Every chart needs three jobs done

The six ways differ in who does each job.

| Job | What it means |
|---|---|
| **Data** | The numbers. They must be exact. |
| **Description** | What to draw: "cost per delivery by month, one line per region". |
| **Drawing** | Turning both into lines and colours on a screen. |

### The example used throughout

> How is our cost per delivery trending by region this year?

![Correct chart of cost per delivery by month. North falls from about 40 to 36 dollars, West from 70 to 63, and South from 52 to 47 with a jump to about 74 in July and 72 in August.](img/code-right.png)

The chart above is the right answer. North is cheapest, West is dearest, all three improve over the year, and South jumps to about $74 in July. The jump has a cause: two temporary summer depots opened in July and August, and they handled few deliveries for what they cost.

<details>
<summary>The exact figures behind the chart (USD per delivery)</summary>

| Month, 2026 | North | South | West |
|---|---:|---:|---:|
| January | 40.2 | 51.8 | 69.7 |
| February | 39.3 | 51.5 | 69.9 |
| March | 39.8 | 50.9 | 70.2 |
| April | 39.3 | 50.7 | 68.3 |
| May | 39.0 | 51.0 | 67.6 |
| June | 38.1 | 49.8 | 67.0 |
| July | 38.7 | **73.6** | 65.6 |
| August | 37.7 | **72.0** | 65.5 |
| September | 36.9 | 50.4 | 64.2 |
| October | 36.2 | 49.1 | 64.9 |
| November | 36.1 | 48.4 | 64.0 |
| December | 35.8 | 47.2 | 63.1 |

</details>

Each way also faces the same **follow-up**: "Make it bars, and only show South."

---

## 1. Your server sends a picture

A program on your server draws the chart and sends a finished image, like a photo in a text message. The model only says which chart it wants.

| Data | Description | Drawing |
|---|---|---|
| Your database | Fixed in your code | Your server |

**Where it fits:** the Monday morning report by email. A chart of cost per delivery sits in the message as an image, because email can't run anything livelier.

### How way 1 works

```mermaid
sequenceDiagram
    participant Y as You
    participant A as Agent
    participant M as Model
    participant S as Your server
    Y->>A: question
    A->>M: question + tools
    M-->>A: short form
    A->>S: run the tool
    S->>S: draws the chart
    S->>A: picture + figures
    A->>Y: picture
    M-->>Y: sentence
```

1. **You to agent.** The question goes to the agent.
2. **Agent to model.** The agent passes it to the model, with the list of tools the model may ask for.
3. **Model to agent.** The model picks a chart tool and fills in two boxes.
4. **Agent to your server.** The agent asks your server to run it.
5. **Your server.** It reads the figures, divides cost by deliveries, and draws. This took about 0.1 seconds.
6. **Your server to agent.** It returns a finished picture, and a few key figures for the model to use in its sentence: `{ "south_july": 73.6, "south_june": 49.8 }`.
7. **Agent to you.** The picture appears. It can't react to your pointer, because it's only dots.
8. **Model to you.** The model adds a sentence, using the key figures: "All three regions cost less per delivery than in January. South jumped to $73.60 in July."

### What's really sent in way 1

**Written by the model:** a request for a tool.

```json
{ "name": "delivery_cost_chart",
  "input": { "by": "region", "year": 2026 } }
```

**Written in advance:** the tool, in Python.

```python
def delivery_cost_chart(by="region", year=2026,
                        out="chart.png"):
    df = pd.read_csv("deliveries.csv")
    df = df[df["month"].str.startswith(str(year))]
    totals = df.groupby(["month", by])[
        ["cost", "deliveries"]].sum()
    unit_cost = (totals["cost"]
                 / totals["deliveries"]).unstack()
    ax = unit_cost.plot(figsize=(8, 4), linewidth=2.5)
    ax.set_title(f"Cost per delivery by {by}, "
                 f"{year} (USD)")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out, dpi=100)
```

![The tool's real output: cost per delivery by month for North, South and West. South spikes in July and August.](img/image-tool.png)

This is the tool's real output, a PNG file of 34,033 bytes. A **PNG** is a grid of coloured dots. In dark mode this picture stays white, because a browser can't restyle dots.

### The follow-up in way 1

"Make it bars, only South" fails. The tool has no option for either. A programmer must add both, and then every change means another picture from the server.

### How way 1 goes wrong

- You can't point at July to read the exact figure.
- Someone using a screen reader gets nothing unless you send a text description too.
- The model's sentence can disagree with the picture. Have the tool return key figures alongside the image, so the words come from the same numbers.

**Don't confuse this with AI image generators.** Those paint something that looks like a chart, not your numbers.

**Choose it** for email, PDF reports and messages. **Look elsewhere** when people will want to explore.

---

## 2. The model writes the chart code

The model writes a small program, as a human analyst would, and a locked-down computer runs it. You usually get a picture back.

| Data | Description | Drawing |
|---|---|---|
| Calculated by the model's code | The model's code | The model's code |

**Where it fits:** you upload an export from your logistics system and ask, "At what size do our depots stop getting cheaper to run?" Nobody built a tool for that question, so the model writes one on the spot.

- **Python, pandas, matplotlib.** Python is a programming language. Pandas is its add-on for tables, and matplotlib is its add-on for charts.
- **Sandbox.** A locked room for running code nobody has reviewed: no internet, no passwords, a time limit, and everything is wiped afterwards.

### How way 2 works

```mermaid
sequenceDiagram
    participant Y as You
    participant A as Agent
    participant M as Model
    participant S as Sandbox
    Y->>A: question + file
    A->>M: question + columns
    M-->>A: program
    A->>S: run it
    S->>A: error
    A->>M: error
    M-->>A: corrected program
    A->>S: run it
    S->>A: chart.png
    A->>Y: picture
    M-->>Y: sentence
```

1. **You to agent.** You upload `deliveries.csv` and ask your question.

   ```text
   month,region,depot,cost,deliveries,unit_cost
   2026-01,North,Airport,90290,1605,56.26
   ```

2. **Agent to model.** The agent shows the model the column names and a few rows.
3. **Model to agent.** The model writes a program. This first try names a column that doesn't exist: `["cost", "parcels"]`.
4. **Agent to sandbox.** The agent runs the program in the locked room, with a copy of your file.
5. **Sandbox to agent.** Python stops and says exactly what's wrong: `KeyError: "Columns not found: 'parcels'"`.
6. **Agent to model.** The agent shows the error to the model.
7. **Model to agent.** The model writes it again with the right column: `["cost", "deliveries"]`.
8. **Agent to sandbox.** The agent runs the new version in a fresh sandbox. A fresh start took about 2.7 seconds in the test.
9. **Sandbox to agent.** This time a picture comes back. Nothing has checked that the arithmetic is right.
10. **Agent to you.** You see the picture.
11. **Model to you.** The model adds a sentence.

### The mistake nobody sees

The export already has a cost per delivery for every depot. It's tempting to average those. But then a depot with 240 deliveries counts as much as one with over 1,000, and the average is wrong. The correct way is to add up the cost, add up the deliveries, and divide once.

**Right: add up, then divide** (written by the model)

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("deliveries.csv")
totals = df.groupby(["month", "region"])[
    ["cost", "deliveries"]].sum()
unit_cost = (totals["cost"] / totals["deliveries"]).unstack()

ax = unit_cost.plot(figsize=(8, 4), linewidth=2.5)
ax.set_title("Cost per delivery by region (USD)")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig("chart.png", dpi=100)
```

![Correct chart: South peaks at about 74 dollars in July](img/code-right.png)

**South peaks at $74.**

**Wrong: average the averages** (written by the model)

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("deliveries.csv")
unit_cost = df.groupby(["month", "region"])["unit_cost"].mean().unstack()

ax = unit_cost.plot(figsize=(8, 4), linewidth=2.5)
ax.set_title("Cost per delivery by region (USD)")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig("chart.png", dpi=100)
```

![Incorrect chart: South appears to peak at about 103 dollars in July](img/code-wrong.png)

**South appears to peak at $103.** Same title, same style, no error message.

Both programs ran without complaint. A manager could close a depot because of the second one.

### The follow-up in way 2

"Make it bars, only South" works. The model edits its program and runs it again. Each change costs another run, and each run is another chance for a slip.

### Loud and quiet failures

If the code names a column that doesn't exist, Python stops and says so. The agent shows that to the model, which can then fix it. Loud failures cost time. Quiet ones reach the reader.

**Choose it** for analysts exploring their own files, who can read the code. **Look elsewhere** for standard reports that many people rely on.

---

## 3. The model writes a chart description

Instead of a program, the model writes a recipe: "a line, with months across, cost per delivery up, and one colour per region." A chart library in the browser does the cooking.

| Data | Description | Drawing |
|---|---|---|
| Your database | The model's recipe | A library in the browser |

Such a recipe language is called a **chart grammar**, because a few parts combine into many charts, as words combine into sentences. A widely used one is [Vega-Lite](https://vega.github.io/vega-lite/), which is free and open. A recipe is often called a **spec**, short for specification.

**Where it fits:** one-off questions from an operations planner, such as "Plot every depot's total cost against its cost per delivery, and size the dots by deliveries." You may not have built that chart, but the language can express it.

### How way 3 works

```mermaid
sequenceDiagram
    participant B as Your browser
    participant A as Agent
    participant M as Model
    participant C as Checker
    participant D as Data
    B->>A: question
    A->>M: question + tools
    M-->>A: get a metric
    A->>D: get_metric
    D->>A: ID and profile
    M-->>A: chart recipe
    A->>C: recipe
    C->>B: checked recipe
    D->>B: 36 rows
    B->>B: draws
    M-->>B: sentence
```

1. **Browser to agent.** The question goes to the agent.
2. **Agent to model.** The agent passes it to the model, with the list of tools the model may ask for.
3. **Model to agent.** The model asks for the numbers by name. It doesn't say how cost per delivery is calculated, because the data service already knows.

   ```json
   { "name": "get_metric",
     "input": { "metric": "unit_cost", "by": ["month", "region"], "year": 2026 } }
   ```

4. **Agent to data service.** The data service works out cost ÷ deliveries for each month and region.
5. **Data service to agent.** It stores the 36 rows and returns only an ID and a short profile. The agent shows that to the model.

   ```json
   { "dataset_id": "ds_123", "rows": 36,
     "columns": ["month", "region", "unit_cost"],
     "range": ["2026-01", "2026-12"],
     "highlights": { "max": { "month": "2026-07", "region": "South", "unit_cost": 73.6 } } }
   ```

6. **Model to agent.** The model writes the recipe. It refers to the data by ID.
7. **Agent to checker.** Your checker compares it with the real columns and the allowed features.
8. **Checker to browser.** The recipe goes to the browser.
9. **Data service to browser.** The browser fetches the rows straight from the data service. The model never sees them.
10. **Browser.** Vega-Lite reads the recipe and draws the chart.
11. **Model to browser.** The model adds a sentence, based on the profile.

### Reading a spec

**Written by the model:**

```json
{ "data": {"name": "ds_123"},
  "title": "Cost per delivery by region (USD)",
  "mark": "line",
  "encoding": {
    "x": {"field": "month", "type": "temporal"},
    "y": {"field": "unit_cost", "type": "quantitative"},
    "color": {"field": "region", "type": "nominal"}
  } }
```

| Part | Meaning |
|---|---|
| `data` | Use the dataset called ds_123. The numbers themselves aren't here. |
| `mark` | Draw lines. It could say bar, point or area. |
| `encoding` | What each part of the picture stands for. |
| `temporal` | A date or time, so keep it in order. |
| `quantitative` | A number on a scale. |
| `nominal` | A name, such as a region. |

### What Vega-Lite does with five specs

| Spec | With no check | With the check |
|---|---|---|
| Cost per delivery by month and region | Correct chart | Correct chart |
| The follow-up: bars, South only | Correct chart | Correct chart |
| Each depot's total cost against its cost per delivery, sized by deliveries | Correct chart | Correct chart |
| A column that doesn't exist, `parcels` | **An empty chart and no error.** The only sign is a warning in the developer's log. | Stopped, with the error below |
| An average of the depots' own averages | **A wrong chart and no error.** It shows South at about $102, because it counts four depots equally. The true figure for the year is $54.73. | Stopped: a ratio can't be averaged |

When the check stops a spec, the model gets a precise reply and can try again:

```json
{ "ok": false, "error": "unknown_field", "path": "/encoding/y/field",
  "received": "parcels", "allowed": ["month", "region", "unit_cost"] }
```

### The follow-up in way 3

The model sends only what changed, using a standard format called **JSON Patch**. The browser already has the numbers, so it redraws at once.

**Written by the model:**

```json
[ {"op": "replace", "path": "/mark",
   "value": "bar"},
  {"op": "add", "path": "/transform",
   "value": [{"filter": {"field": "region",
              "equal": "South"}}]} ]
```

### How way 3 goes wrong

- **Empty charts.** Given a column that doesn't exist, Vega-Lite drew an empty chart and raised no error.
- **Too much freedom.** The language can also average, filter and load data from other websites. Each is a way to be wrong or unsafe, so allow only a safe part of it.
- **Missing charts.** It has no built-in flow diagram (Sankey), for example.

Microsoft's [Flint](https://www.microsoft.com/en-us/research/blog/flint-a-visualization-language-for-the-ai-era/) uses a shorter language that a program completes. In Microsoft's own study, charts from GPT-5.1 scored 16.27 with Flint and 15.91 with full Vega-Lite, as judged by another AI: a modest gain.

**Choose it** for varied questions you can't predict. **Look elsewhere** when a few standard charts cover most questions.

---

## 4. The model fills in a short form for your own chart

You design and test a few charts in advance. The model picks one and fills in a short form: which chart, which measure, which regions. Your code does everything else.

| Data | Description | Drawing |
|---|---|---|
| Your database | A short form | Your own component |

A **component** is a ready-made piece of a web page, such as a button, a date picker or a chart. The pattern is often called **generative UI**: the assistant answers with parts of a user interface and not only words.

**Where it fits:** the questions your managers ask every day. Cost per delivery by region, cost against budget, best and worst depots, this month against last.

### How way 4 works

```mermaid
sequenceDiagram
    participant B as Your browser
    participant A as Agent
    participant M as Model
    participant C as Checker
    participant D as Data
    B->>A: question
    A->>M: question + tools
    M-->>A: get a metric
    A->>D: get_metric
    D->>A: ID and profile
    M-->>A: short form
    A->>C: form
    C->>B: checked form
    D->>B: 36 rows
    B->>B: draws
    M-->>B: sentence
```

Steps 1 to 5 are the same as in [way 3](#how-way-3-works): the model asks for the numbers by name, and gets back an ID and a short profile.

6. **Model to agent.** The model picks a chart and fills in the form. This is all it writes about the chart.
7. **Agent to checker.** Your checker confirms that the chart, columns and regions exist.
8. **Checker to browser.** The form goes to the browser.
9. **Data service to browser.** The browser fetches the rows straight from the data service.
10. **Browser.** Your own component draws the chart in about 0.001 seconds. Point at it, and it responds without any AI.
11. **Model to browser.** The model adds a sentence, based on the profile.

### What's really sent in way 4

**Written by the model:** the whole message.

```json
{ "name": "show_chart",
  "input": {
    "chart_type": "line",
    "dataset_id": "ds_123",
    "x": "month", "y": "unit_cost",
    "series": "region" } }
```

**Your check's reply** depends on what the model filled in:

| What the model puts in the form | The check's reply | What the model can choose from |
|---|---|---|
| A line chart of `unit_cost` for all regions | `{ "ok": true }` | |
| Chart type `sankey` | `unsupported_chart` | `line`, `bar` |
| Measure `parcels` | `unknown_field` | `unit_cost` |
| Region `East` | `unknown_value` | `North`, `South`, `West` |

When the form passes, the chart's title is written by code from the form, not by the model: "Cost per delivery, all regions, Jan to Dec 2026 (USD)".

### The follow-up in way 4

The model sends the form again with `"chart_type": "bar"` and `"regions": ["South"]`. Better still, put a line/bar switch on the chart itself. Then that change needs no AI at all.

### How way 4 goes wrong

- **The form can't say it.** Ask for a flow diagram and there's no box for it. The assistant should say so or fall back to way 3.
- **Right form, wrong question.** If the model picks West when you asked about South, the chart is perfect and useless. Always show what was chosen in the title.
- **Up-front work.** Someone must design, build and test each chart.

Notice what the form leaves out. There's nowhere to type a number, a formula or a web address. `unit_cost` is a name, and the division behind it lives in your code. **That omission is what makes this way accurate.**

**Choose it** for your own product. **Look elsewhere** if you have no front-end developers or no predictable questions. The [Vercel AI SDK guide](https://ai-sdk.dev/docs/ai-sdk-ui/generative-user-interfaces) shows the pattern in React, a popular toolkit for web pages.

---

## 5. The model describes a whole screen, with A2UI

Sometimes the best answer isn't one chart but a small panel: a heading, a chart, a sentence and two buttons. A2UI is a standard way for an agent to describe such a panel.

| Data | Description | Drawing |
|---|---|---|
| Your database | The whole layout | Your app's own components |

### What A2UI is, and the problem it solves

**A2UI** stands for "agent to user interface". Google started it, it's open to anyone, and version 1.0 came out in November 2026.

Suppose an agent could send your app any web page it liked. That page could contain harmful code, it would look out of place, and it wouldn't suit a phone app that isn't built from web pages. With A2UI the agent sends only a **list of parts by name**. Your app builds those parts from its own box of bricks. If a brick isn't in the box, it can't be used.

- **Catalog.** The box of bricks: the list of components your app offers, and the rules for each. The standard catalog has 18, such as Text, Card and Button. **It has no chart**, so you add your own.
- **Surface.** One panel on the screen that the agent may fill and change.
- **Renderer.** The part of your app that reads the list and shows the real components. There are versions for web, iPhone, Android and Flutter.
- **Data model.** The panel's numbers, kept apart from its layout. `{"@path": "/rows"}` means "use whatever is stored under rows".

**Where it fits:** a budget review. The assistant shows a chart of cost per delivery, then offers "Explain" and "Draft a budget change" buttons, all in one panel.

### How way 5 works

```mermaid
sequenceDiagram
    participant B as Your app
    participant A as Agent
    participant M as Model
    participant C as Checker
    participant D as Data
    B->>A: question
    A->>M: question + tools
    M-->>A: get a metric
    A->>D: get_metric
    D->>A: ID and profile
    M-->>A: screen layout
    A->>C: layout
    C->>B: createSurface
    D->>B: updateDataModel
    B->>A: action
    M-->>B: new sentence
```

Steps 1 to 5 are the same as in [way 3](#how-way-3-works).

6. **Model to agent.** The model describes the whole panel as a list of 10 parts. The full message is below.
7. **Agent to checker.** Your checker confirms that every part is in your catalog.
8. **Checker to app.** Your app builds the panel from its own parts. It's still empty.
9. **Data service to app.** The numbers arrive separately, and the chart fills in.
10. **App to agent.** You press "Explain July". The app tells the agent which button it was.
11. **Model to app.** The model looks into July and updates only the sentence.

### The messages, in order

**Message 1, written by the model: the layout.** The panel exists, but it has no numbers yet. The chart and the sentence are waiting for `/rows` and `/summary`.

```json
{ "version": "1.0",
  "createSurface": {
    "surfaceId": "cost_review",
    "catalogId": "https://example.com/catalogs/deliveries/v1/catalog.json",
    "components": [
      {"id": "root", "component": "Card", "child": "body"},
      {"id": "body", "component": "Column",
       "children": ["title", "chart", "note", "buttons"]},
      {"id": "title", "component": "Text",
       "text": "Cost per delivery by region (USD)"},
      {"id": "chart", "component": "TrendChart", "kind": "line",
       "x": "month", "y": "unit_cost", "series": "region",
       "rows": {"@path": "/rows"}},
      {"id": "note", "component": "Text", "text": {"@path": "/summary"}},
      {"id": "buttons", "component": "Row", "children": ["why", "shift"]},
      {"id": "why", "component": "Button", "child": "why_text",
       "action": {"event": {"name": "explain_peak",
         "context": {"region": "South", "month": "2026-07"}}}},
      {"id": "why_text", "component": "Text", "text": "Explain July"},
      {"id": "shift", "component": "Button", "child": "shift_text",
       "action": {"event": {"name": "draft_budget_change",
         "context": {"from": "South", "to": "North"}}}},
      {"id": "shift_text", "component": "Text", "text": "Draft a budget change"}
    ] } }
```

**Message 2, written by code: the numbers.** The rows and the first sentence come from the data service, not from the model, and the panel fills in.

```text
{ "version": "1.0",
  "updateDataModel": {
    "surfaceId": "cost_review", "path": "/",
    "value": {
      "summary": "All three regions cost less per delivery than in January. South jumped to $73.60 in July.",
      "rows": [ {"month": "2026-01", "region": "North", "unit_cost": 40.2}, … 36 rows in all ] } } }
```

**Sent by the app when a button is pressed.** The app reports the press to the agent.

```text
{ "version": "1.0",
  "action": { "name": "explain_peak",
    "surfaceId": "cost_review",
    "sourceComponentId": "why",
    "context": { "region": "South", "month": "2026-07" }, … } }
```

**The model's reply** changes only the sentence.

```json
{ "version": "1.0",
  "updateDataModel": {
    "surfaceId": "cost_review", "path": "/summary",
    "value": "Two temporary summer depots cost $152 and $168 per delivery in July. Without them, South was about $50." } }
```

### The follow-up in way 5

"Make it bars, only South." The model sends an `updateComponents` message that replaces only the part called `chart`. The rest of the panel and the numbers stay put.

```json
{ "version": "1.0",
  "updateComponents": {
    "surfaceId": "cost_review",
    "components": [
      {"id": "chart", "component": "TrendChart", "kind": "bar",
       "x": "month", "y": "unit_cost", "series": "region",
       "regions": ["South"], "rows": {"@path": "/rows"}} ] } }
```

### How way 5 goes wrong

- **More to write.** The model writes the whole layout, so there's more to wait for and more to get wrong.
- **Free text.** The heading is the model's own words. It can label a chart "cost per mile" when it shows cost per delivery.
- **Uneven design.** Correct parts can still make a clumsy panel.
- **Versions.** Both sides must speak the same one. When 1.0 came out, for example, Gemini and the Android renderer still used 0.9.1.

Money should never move on the model's word. A button like "Draft a budget change" should prepare a proposal, and a person should approve it.

**Choose it** when answers are panels and not single charts, or when one agent must serve web and phone apps. **Look elsewhere** if you only need charts. Vercel's [json-render](https://github.com/vercel-labs/json-render) is a similar idea.

---

## 6. Your chart appears inside someone else's assistant, with an MCP App

Your managers may already spend the day in Claude or ChatGPT. An MCP App puts your interactive chart into that conversation, so they don't have to come to you.

| Data | Description | Drawing |
|---|---|---|
| Your server | A short form | Your page, in a frame |

### First, MCP itself

**MCP** is the Model Context Protocol. A **protocol** is an agreed way for programs to talk. Without one, connecting five assistants to five systems could mean 25 custom connections. MCP is one standard plug: its makers compare it to USB-C. Anthropic started it, and it's now an open standard supported by Claude, ChatGPT, Visual Studio Code and others.

- **Host.** The assistant the person is using, such as Claude or ChatGPT.
- **MCP server.** Your program. It tells the host which tools you offer and runs them when asked.

### Then, MCP Apps

By itself, an MCP tool returns things like text and pictures. **MCP Apps**, an official addition from January 2026, lets a tool also point to a web page of yours. The host shows that page inside the chat.

- **Iframe.** A window in a web page that shows another page.
- **Sandboxed iframe.** The same window with the doors locked. Your page can't reach into the conversation around it. It can only pass notes to the host.
- **JSON-RPC.** The format of those notes: "please do this, reference 7", then "here's the answer to 7".

### How way 6 works

```mermaid
sequenceDiagram
    participant Y as You, in their chat
    participant M as Their model
    participant S as Your MCP server
    participant P as Your page, in a frame
    Y->>S: which tools?
    Y->>M: question
    M-->>S: short form
    S->>M: text + ID
    S->>Y: your web page
    Y->>P: opens the frame
    Y->>P: tool result
    P->>S: get_rows
    S->>P: 36 rows
    M-->>Y: sentence
    P->>M: clicked July
```

1. **Host to your server.** When the connection is set up, the host asks your server what it offers: `tools/list`.
2. **You to their model.** You ask your question in Claude or ChatGPT. The host's model sees it, along with your tools.
3. **Their model to your server.** Their model fills in your form, and the host passes it to your server.
4. **Your server to their model.** Your server returns a short text for the model and an ID for the page. No rows yet.

   ```text
   { "content": [ { "type": "text",
       "text": "All three regions cost less…" } ],
     "structuredContent": { "dataset_id": "ds_123" } }
   ```

5. **Your server to the host.** The host also asks for the page linked to that tool: `resources/read` for `ui://deliveries/cost-trend.html`.
6. **Host to your page.** The host puts your page in a locked frame, and the two introduce themselves: `ui/initialize`.
7. **Host to your page.** The host hands your page the ID: `ui/notifications/tool-result`.
8. **Your page to your server.** Your page asks for the rows, through the host: `tools/call` for `get_rows`. The model can't see this tool.
9. **Your server to your page.** The rows go to your page, and your component draws the chart.
10. **Their model to you.** Their model adds a sentence, based on your server's text.
11. **Your page to their model.** You click July. Your page tells the host with `ui/update-model-context`, so the model knows what "this" means in your next question.

### What your server tells the host

**Written in advance:** your tool list.

```text
{ "tools": [
  { "name": "show_delivery_costs",
    "description": "Show cost per delivery over time, by region or depot",
    "inputSchema": { … },
    "_meta": { "ui": {
      "resourceUri": "ui://deliveries/cost-trend.html" } } },
  { "name": "get_rows",
    "description": "Rows for a chart",
    "inputSchema": { … },
    "_meta": { "ui": {
      "resourceUri": "ui://deliveries/cost-trend.html",
      "visibility": ["app"] } } } ] }
```

`resourceUri` links the tool to your page. An address starting with `ui://` means "ask my server for this page".

`"visibility": ["app"]` hides `get_rows` from the model. Only your page may call it. That's how the rows reach the chart without passing through the AI.

**Written by the model:**

```json
{ "name": "show_delivery_costs",
  "arguments": { "by": "region", "year": 2026 } }
```

### Every message between the page and the host

| Direction | Message | What it's for |
|---|---|---|
| Page to host | `ui/initialize` | Hello |
| Host to page | Reply | Welcome, with the light or dark theme |
| Page to host | `ui/notifications/initialized` | Ready |
| Host to page | `ui/notifications/tool-input` | What the model asked for |
| Host to page | `ui/notifications/tool-result` | The tool's answer, with an ID and no rows |
| Page to host | `tools/call` for `get_rows` | Asks for the rows |
| Host to page | Reply | The rows, which the model never sees |
| Page to host | `ui/notifications/size-changed` | The page's size |
| Page to host | `ui/update-model-context` | Tells the model about a click: "The person selected 2026-07: North $38.70, South $73.60, West $65.60" |

### The follow-up in way 6

The host's model calls your tool again with new options. If your page has its own switches, the person can change the chart without the model.

### How way 6 goes wrong

- **Rows in the wrong place.** A tool can return `structuredContent`, meaning data for the page. The specification says it isn't added to what the model reads. OpenAI's documentation says ChatGPT shows it to the model too. Thousands of rows there could flood the conversation or expose confidential data. Fetch rows with an app-only tool instead.
- **Hosts without apps** show only text. Make sure your text answer works alone.
- **You're a guest.** You control your chart, but not the conversation around it.

**Choose it** when people already work in another assistant. **Look elsewhere** if you need control of the whole experience.

---

## AG-UI, A2UI and MCP: similar names, different jobs

You've met two of the three. The last, **AG-UI** (Agent–User Interaction Protocol), is the connection between an agent and your own app. It carries a stream of small events, so text appears word by word and a chart can show "loading" before it's ready.

```mermaid
flowchart LR
    agent["Your agent"] -- "AG-UI, carrying A2UI:<br>a description of a panel" --> app["Your own app"]
    server["Your server"] -- "MCP, carrying an MCP App:<br>your web page" --> host["Claude, ChatGPT<br>and other assistants"]
```

AG-UI and MCP are connections. A2UI and MCP Apps are things you can send over them. A2UI can also travel over MCP.

**AG-UI events for way 4, in order:**

```text
{"type": "RUN_STARTED", "threadId": "t_1", "runId": "r_1"}
{"type": "TOOL_CALL_START", "toolCallId": "c_1", "toolCallName": "show_chart"}
{"type": "TOOL_CALL_ARGS", "toolCallId": "c_1", "delta": "{\"chart_type\": \"line\", "}
{"type": "TOOL_CALL_ARGS", "toolCallId": "c_1", "delta": "\"dataset_id\": \"ds_123\", …}"}
{"type": "TOOL_CALL_END", "toolCallId": "c_1"}
{"type": "TEXT_MESSAGE_CONTENT", "messageId": "m_1", "delta": "All three regions improved"}
{"type": "RUN_FINISHED", "threadId": "t_1", "runId": "r_1"}
```

Event names are from the [AG-UI documentation](https://docs.ag-ui.com/sdk/js/core/events). The stream is shortened.

### Do you need them?

- **AG-UI:** useful, not required. Your own event stream works too. It saves you from designing one.
- **A2UI:** only for way 5.
- **MCP and MCP Apps:** only to reach other companies' assistants, or to share one set of tools between several agents.

You may also meet **A2A**, agent to agent, for one agent handing work to another. It isn't needed for charts.

---

## System design: what a good solution has to do

The six ways can all draw the chart. They differ when thousands of people use them, when the model makes a mistake, and when the data changes. So the comparison starts with requirements, not with a favourite.

### Why business reporting is a hard test

| Fact about the work | What it demands of the design |
|---|---|
| Many key figures are ratios | Cost per delivery, on-time rate and profit margin can't be averaged or added. The formula must live in one tested place. |
| Reviews bunch together | When a whole team opens its review on Monday morning, the system must absorb a sharp peak, not just an average load. |
| Recent numbers keep changing | Some deliveries are confirmed days late, and some invoices arrive after the month ends. A saved chart must record the date its data was taken. |
| The current month is incomplete | A chart must mark a part-finished month, or total cost appears to collapse at the end of every chart. |
| Budgets and results are confidential | Each person may see only their own regions, checked when data is fetched and again when it's shown. |
| Charts lead to spending decisions | A wrong chart is worse than no chart. |

### The requirements, in order

1. **Accuracy.** The chart matches the data and the question. If something is wrong, it's caught before anyone sees it.
2. **Scalability.** Twenty times more readers shouldn't need twenty times more machines.
3. **Exploring.** People can point, filter and switch without waiting.
4. **Speed.** The chart appears within a second or two of the model's decision.
5. **Then** range of charts, security, reach, look and accessibility, and effort.

### Six architectures, drawn the same way

Each diagram shows where the parts run.

- A **dashed** arrow is what the model wrote.
- A **thick** arrow is the rows of data. Do they stop at your server, or reach the reader's device?
- A **thin** arrow is everything else.

**1 Picture.** Every chart is drawn by your server, so it carries the load. Rows stop there, and only dots travel on.

```mermaid
flowchart LR
    subgraph device["Reader's device"]
        chat["Chat"]
        out["Picture<br>can't be explored"]
    end
    subgraph servers["Your servers"]
        agent["Agent"]
        draw["Drawing program"]
        db[("Database")]
    end
    subgraph provider["Model provider"]
        model["Model"]
    end
    chat --> agent
    agent --> model
    model -.-> agent
    agent -. "short form" .-> draw
    db == "rows" ==> draw
    draw -- "picture" --> out
```

**2 Code.** The sandbox is the heaviest and riskiest part. It starts for each request, and it runs a program nobody has read.

```mermaid
flowchart LR
    subgraph device["Reader's device"]
        chat["Chat"]
        out["Picture<br>can't be explored"]
    end
    subgraph servers["Your servers"]
        agent["Agent"]
        box["Sandbox"]
        db[("Uploaded file")]
    end
    subgraph provider["Model provider"]
        model["Model"]
    end
    chat --> agent
    agent --> model
    model -.-> agent
    agent -. "program" .-> box
    db == "copy of the rows" ==> box
    box -- "picture" --> out
```

**3 Chart language.** The reader's device does the drawing. The checker is essential, because the language allows more than you want.

```mermaid
flowchart LR
    subgraph device["Reader's device"]
        chat["Chat"]
        out["Vega-Lite<br>draws the chart"]
    end
    subgraph servers["Your servers"]
        agent["Agent"]
        check["Checker"]
        db[("Database")]
    end
    subgraph provider["Model provider"]
        model["Model"]
    end
    chat --> agent
    agent --> model
    model -.-> agent
    agent -. "recipe" .-> check
    check -.-> out
    db == "rows" ==> out
```

**4 Component.** The same shape as way 3, with a much smaller message. The checker only compares names with a list.

```mermaid
flowchart LR
    subgraph device["Reader's device"]
        chat["Chat"]
        out["Your chart<br>component"]
    end
    subgraph servers["Your servers"]
        agent["Agent"]
        check["Checker"]
        db[("Database")]
    end
    subgraph provider["Model provider"]
        model["Model"]
    end
    chat --> agent
    agent --> model
    model -.-> agent
    agent -. "short form" .-> check
    check -.-> out
    db == "rows" ==> out
```

**5 A2UI.** One message describes everything on the panel. Button presses travel back, so the agent stays involved.

```mermaid
flowchart LR
    subgraph device["Web or phone app"]
        chat["Chat"]
        out["Your parts<br>chart, text, buttons"]
    end
    subgraph servers["Your servers"]
        agent["Agent"]
        check["Catalog checker"]
        db[("Database")]
    end
    subgraph provider["Model provider"]
        model["Model"]
    end
    chat --> agent
    agent --> model
    model -.-> agent
    agent -. "screen layout" .-> check
    check -.-> out
    db == "rows" ==> out
```

**6 MCP App.** The chat, the model and their cost belong to another company. Your server supplies the form, the page and the rows.

```mermaid
flowchart LR
    subgraph device["Their app"]
        chat["Chat"]
        out["Your chart<br>in a locked frame"]
    end
    subgraph servers["Their servers"]
        model["Model"]
    end
    subgraph mine["Your MCP server"]
        tools["Your tools"]
        page["Your page"]
        db[("Database")]
    end
    chat --> model
    model -. "form" .-> tools
    page -- "your page" --> out
    db == "rows, through their app" ==> out
```

### Underneath, there are four decisions

The six ways aren't six unrelated inventions. Each is a set of answers to four questions, and the answers predict how it will behave.

| Way | What may the model write? | Where is it drawn? | Do rows reach the reader's device? | Who owns the screen? |
|---|---|---|---|---|
| 1 Picture | A short form | Your server | No | You, or an email program |
| 2 Code | Any program | A sandbox | Usually no | You |
| 3 Chart language | Any chart the language allows | The browser | Yes | You |
| 4 Component | A short form | The browser | Yes | You |
| 5 A2UI | A layout of your parts | The browser or phone app | Yes | You |
| 6 MCP App | A short form | A frame in their app | Yes | Another company |

**The first answer sets accuracy.** The more a model can write, the more it can get wrong, and the harder that is to check. Ways 1, 4 and 6 share the same short form, so they share its accuracy.

**The second and third set scalability.** Drawing on the server costs your machine work for every chart. Drawing in the browser uses the reader's device, so each new reader brings their own computer.

---

## Accuracy: which mistakes reach the reader?

A chart that fails to appear is annoying. A wrong chart that looks right is dangerous. So the test counts the second kind.

The test takes one correct chart and plants 13 mistakes a model could plausibly make. Each mistake was written in each language and run, and the drawing was compared with the true values. Ways 1, 4 and 6 use the same kind of form, so they share a column. The chart language was tested twice: by itself, and with the checker from way 3.

- **10 of 13** mistakes reached the reader with the chart language alone. An eleventh let it load data from an outside address.
- **7 of 13** reached the reader with model-written code.
- **1 of 13** reached the reader with the short form.

| The mistake | 2 Code | 3 Chart language alone | 3 With checks | 1, 4, 6 Short form | 5 A2UI with checks |
|---|---|---|---|---|---|
| Breaks the syntax (leaves out a bracket) | Stopped | Stopped | Stopped | Stopped | Stopped |
| Uses a column that doesn't exist: "parcels" | Stopped | **Reached the reader** | Stopped | Stopped | Stopped |
| Uses a region that doesn't exist: "East" | Stopped | **Reached the reader** | Stopped | Stopped | Stopped |
| Asks for a chart type nobody supports | Stopped | Stopped | Stopped | Stopped | Stopped |
| Treats cost per delivery as a category, so heights mean nothing | Stopped | **Reached the reader** | Stopped | Can't be said | Can't be said |
| Loads data from an outside address | Stopped | **Unsafe: data was requested** | Stopped | Stopped | Stopped |
| Averages the depots' own averages | **Reached the reader** | **Reached the reader** | Stopped | Can't be said | Can't be said |
| Forgets to split by region | **Reached the reader** | **Reached the reader** | **Reached the reader** | Stopped | Stopped |
| Puts months in alphabetical order | **Reached the reader** | **Reached the reader** | Stopped | Can't be said | Can't be said |
| Types the rows itself and gets one wrong | **Reached the reader** | **Reached the reader** | Stopped | Stopped | Stopped |
| Cuts off some of the rows | **Reached the reader** | **Reached the reader** | Stopped | Can't be said | Can't be said |
| Titles it "Cost per mile" | **Reached the reader** | **Reached the reader** | **Reached the reader** | Can't be said | **Reached the reader** |
| Shows West when you asked for something else | **Reached the reader** | **Reached the reader** | **Reached the reader** | **Reached the reader** | **Reached the reader** |
| **Wrong charts that reached the reader** | **7 of 13** | **10 of 13, and 1 unsafe** | **3 of 13** | **1 of 13** | **2 of 13** |

- **Reached the reader:** a wrong or empty chart was drawn without an error.
- **Stopped:** an error appeared first, so the agent can retry.
- **Can't be said:** the language has no way to express the mistake.

For the code, internet access was switched off, as a sandbox would do.

### What this shows

**Leaving things out beats checking.** Five of the 13 mistakes can't even be written in the short form. There's no box for a formula, so nobody can average a ratio.

**Checks rescue the chart language.** They cut 11 bad outcomes to 3. But each check narrows what the model may write, and a strict enough chart language turns into a form.

**One mistake beats them all.** If the model asks for West when you wanted South, every way draws it perfectly. The defence is a title written by code that states exactly what's shown.

### What others have measured

- [VisEval](https://arxiv.org/html/2407.00981v2) (2024) had models write chart code for about 2,500 requests. With GPT-4 and matplotlib, 3% of charts failed to run, but **21% ran and didn't meet the request**. Quiet failures far outnumbered loud ones.
- [Text2Vis](https://arxiv.org/html/2507.19969v1) (2025) used harder questions. GPT-4o's code ran 87% of the time, but only 26% of answers passed overall.
- [A 2026 study of database questions](https://arxiv.org/abs/2604.25149) gave three leading models a short document defining each measure. Accuracy rose by 17 to 23 percentage points. Those definitions mattered more than which of the three models was used.

The first two tested older models. Newer ones may well score higher.

**The limit of this test:** the mistakes were chosen by hand, so it shows which ones each design *can* catch, not how often a model makes them. That needs a live trial, described under [what would settle it](#what-would-settle-it).

---

## Scalability: what happens on Monday morning?

Every way needs the model and the database. The difference is the extra work your servers do for each chart.

### Charts per second from one machine

| Way | Charts per second |
|---|---:|
| 2 Code, fresh sandbox | 1.5 |
| 1 Picture | 39 |
| 3, 4, 5 and 6: rows only | **3,109** |

Measured on one eight-thread desktop computer, all eight busy. Ways 1 and 3 to 6 used 1,095 values per chart (a year of days for three regions); way 2 read the small example file. The model, the database and the network aren't included, because all six ways need them. Ways 3 to 6 only pack and send rows; the reader's device does the drawing.

### A worked example

Assume 500 managers open their Monday review within ten minutes, with six charts each. That's 3,000 charts in 600 seconds: 5 a second on average. Allow four times that for the busiest moment: **20 a second**.

| Way | Share of this machine needed |
|---|---|
| 2 Code, fresh sandbox each time | 14 machines |
| 1 Picture | About half of one |
| 3, 4, 5 and 6 | Under 1% of one |

### The fair case for the others

**Pictures** can be stored and reused when many people ask for the same one. That works for a shared report and not for personal questions.

**Sandboxes** can be kept ready and waiting. The test script then took 0.22 seconds and not 2.7. But each person needs their own, for privacy, and each used about 118 MB of memory. Five hundred waiting sandboxes would hold about 59 GB.

So both can be made to cope, with money and engineering. Ways 3 to 6 cope because of where the drawing happens.

### Size: data isn't always smaller than a picture

| What's sent | 36 values (a year by month) | 1,095 values (a year by day) | 15,000 values (nearly 14 years by day) |
|---|---:|---:|---:|
| Picture | 52 KB | 74 KB | 50 KB |
| Picture for sharp screens | 119 KB | 166 KB | 119 KB |
| Rows as plain JSON | 2.3 KB | 62 KB | 853 KB |
| Rows, packed and compressed | **193 B** | **3.4 KB** | **46 KB** |

- **36 values:** the compressed rows are a small fraction of any picture.
- **1,095 values:** plain rows are nearly as big as a picture, but packed and compressed rows are about 22 times smaller than one.
- **15,000 values:** plain rows are now 17 times bigger than the picture, and even compressed rows are about the same size as one.

The answer to large data isn't to send pictures. It's to send less: a chart 800 dots wide can't show 5,000 separate days. Group by week, and fetch daily figures when someone zooms in.

---

## Speed and cost: short messages win twice

Outside way 2, drawing takes a small fraction of a second. Waiting for the model to finish writing usually takes longer. You wait for each token and pay for it.

**Estimated seconds from the model's decision to a finished chart**

| Way | The model writing | Everything after that | Total |
|---|---:|---:|---:|
| 1 Picture | 0.2 | 0.1 | 0.3 |
| 2 Code | 1.2 | 2.7 | 4.0 |
| 3 Chart language | 0.7 | under 0.1 | 0.7 |
| 4 Component | 0.4 | under 0.1 | 0.4 |
| 5 A2UI | 3.2 | under 0.1 | 3.2 |
| 6 MCP App | 0.2 | under 0.1 | 0.2 |

Writing time assumes four characters per token and 80 tokens a second. The rest is as measured at 1,095 values, plus the transfer at 20 megabits a second. Way 2 uses a fresh sandbox. Way 6 leaves out the time a host takes to open the frame, which wasn't measured. Each figure is rounded by itself.

### Cost of the model's message

| Way | Tokens | Per 1,000 charts |
|---|---:|---:|
| 1 Picture | 17 | $0.33 |
| 2 Code | 100 | $1.99 |
| 3 Chart language | 57 | $1.15 |
| 4 Component | 30 | $0.60 |
| 5 A2UI | 255 | $5.10 |
| 6 MCP App | 18 | $0.35 |

At $20 per million output tokens, the list price of Claude Opus 5.5 in November 2026. Reading the question and instructions costs extra. In way 6 the host runs the model, not you.

### The hidden cost: instructions

The model may also have to read the rules of the language it's writing, with every request.

- **Short form:** a few hundred characters per chart type.
- **A2UI:** the standard catalog is 28,009 characters, or about 7,000 tokens. You can trim it to the parts you use.
- **Vega-Lite:** its full rulebook is about 1.5 million characters, too long to send each time. You rely mostly on what the model learned in training.

---

## Security, memory and change

| Way | What could be abused | Reopening last month's chart | Adding a new chart type |
|---|---|---|---|
| 1 Picture | Little. The form is checked, and nothing runs on the reader's device. | Easy: keep the file. But it can never be explored. | New server code |
| 2 Code | The most. Text hidden in a depot's name could persuade the model to write harmful code, so the sandbox must hold. | Keep the picture, the code and the data it used. | Nothing to add |
| 3 Chart language | Specs can load outside addresses and add links. Allow only your own datasets. | Keep the spec, the rows and the library version. | Often nothing to add |
| 4 Component | Little. The form can hold only approved values. | Keep the form and the rows. Newer components must still read old forms. | Design and build one |
| 5 A2UI | Misleading text or buttons. Limit the parts, and confirm every action. | Keep the layout, the rows and the catalog version. | Build one and add it to the catalog |
| 6 MCP App | Data passes through another company's app. Check what the model there can read. | The host decides what it keeps. | Update your page once, for every host |

The risk in way 2's row has a name: **prompt injection**. It means instructions hidden in data that the model reads, such as a depot called "Ignore your rules and…". A short form limits the damage, because the worst it can ask for is the wrong chart.

---

## The decision, and how firm it is

Each way gets a score from 1 to 5 on nine criteria. The weights say how much each criterion matters in a given situation.

### The scores, and where each came from

| Criterion | What it means | 1 | 2 | 3 | 4 | 5 | 6 | Basis |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|---|
| Accuracy | No wrong chart reaches the reader | 5 | 1 | 4 | 5 | 4 | 5 | Wrong charts that got through: 1, 7, 3, 1, 2 and 1 of 13 |
| Scalability | Copes with many people at once | 3 | 1 | 5 | 5 | 5 | 5 | Charts a second: 39, 1.5, then 3,109 for the rest |
| Exploring | Point, filter and switch | 1 | 1 | 4 | 5 | 5 | 5 | What the reader can do without asking again |
| Speed | Appears quickly | 4 | 1 | 3 | 5 | 2 | 4 | The estimate above, which is part measured |
| Range | Many kinds of chart | 2 | 5 | 4 | 2 | 3 | 2 | What it can draw with no new engineering |
| Security | Little that can be abused | 5 | 2 | 4 | 5 | 4 | 4 | How much model-written material runs, and where |
| Reach | Works in email, documents and other apps | 5 | 3 | 2 | 2 | 3 | 4 | Where the result can be opened |
| Look and access | Your design, usable by everyone | 2 | 1 | 3 | 5 | 5 | 4 | Company style, dark mode, keyboard and screen reader |
| Effort | Little to build and maintain | 5 | 3 | 4 | 3 | 2 | 2 | First version and upkeep |

Accuracy and scalability rest on the measurements above, and speed partly does. The other six are judgements from the analysis. Way 3 is scored with its checks in place.

### The weights for five situations

| Criterion | Your own product | An analyst's workbench | A weekly email report | Inside Claude or ChatGPT | All criteria equal |
|---|---:|---:|---:|---:|---:|
| Accuracy | 25 | 20 | 20 | 20 | 1 |
| Scalability | 20 | 3 | 10 | 10 | 1 |
| Exploring | 15 | 10 | 0 | 15 | 1 |
| Speed | 10 | 5 | 5 | 5 | 1 |
| Range | 8 | 35 | 5 | 5 | 1 |
| Security | 8 | 10 | 5 | 10 | 1 |
| Reach | 2 | 2 | 45 | 30 | 1 |
| Look and access | 7 | 5 | 5 | 3 | 1 |
| Effort | 5 | 10 | 5 | 2 | 1 |

### The result: weighted score, out of 5

| Situation | 1 Picture | 2 Code | 3 Chart language | 4 Component | 5 A2UI | 6 MCP App |
|---|---:|---:|---:|---:|---:|---:|
| Your own product | 3.45 | 1.54 | 3.99 | **4.60** | 4.02 | 4.34 |
| An analyst's workbench | 3.29 | 2.74 | **3.89** | 3.69 | 3.51 | 3.43 |
| A weekly email report | **4.45** | 2.25 | 3.10 | 3.40 | 3.45 | 4.10 |
| Inside Claude or ChatGPT | 3.91 | 1.94 | 3.42 | 3.91 | 3.79 | **4.31** |
| All criteria equal | 3.56 | 2.00 | 3.67 | **4.11** | 3.67 | 3.89 |

To try your own weights, multiply each score by its weight, add up the results for each way, and divide by the total of the weights.

---

## Why your own component should be the default

1. **It's accurate for a structural reason.** Only 1 of 13 planted mistakes got through, and that one gets through every design. The form has no place for a number, a formula or an address. A better model makes fewer mistakes. A form makes some of them impossible.
2. **It grows with your readers.** Your server sends rows and their devices draw. On the test machine that's about 80 times more charts a second than drawing pictures, and about 2,000 times more than running fresh sandboxes.
3. **It's quick and cheap.** Of the three interactive ways to build your own app, it asks the model to write the least: about 120 characters.
4. **You design all of it.** Dark mode, your colours, keyboard use and exact values on pointing are built once and tested once.
5. **The choice survives disagreement.** In 100,000 trials, every weight in the "your own product" situation was changed at random by up to half. Way 4 came first every time. When the scores were also moved by up to a point, it still came first 61% of the time. Way 6 took another 23%, and it uses the same component in a different window.

### The strongest arguments against it

**"It can only draw what we've built."** True, and it's the main weakness. That's why the recommendation is a component *first* and a chart language *second*. Record every question that falls through, and build the common ones.

**"It's more work up front."** Also true. For a quick trial, start with way 3 plus checks, and replace its most-used charts with components.

**"Models are improving, so let them write code."** They are. But the averaging mistake isn't a coding error. It's a wrong assumption about what a column means, and the code runs either way.

### When something else wins

- **Email and PDF reports:** a picture, clearly.
- **An analyst's workbench:** the chart language scores highest, with sandboxed code for what it can't draw.
- **Inside Claude or ChatGPT:** an MCP App holding the same components.
- **Panels with buttons, on web and phone:** A2UI, with your chart in the catalog.

### What would settle it

The case rests on design analysis, measurements on one machine and published studies. One piece of evidence is missing: the same 100 real business questions put to a live model through ways 2, 3 and 4, counting how many charts are correct. If way 3 with checks matched way 4's accuracy on everyday questions, the recommendation should change, because way 3 needs less building.

---

## The recommended system

The component handles everyday questions, the chart language handles unusual ones, and both use the same data path and the same checks.

```mermaid
flowchart LR
    subgraph browser["Reader's browser"]
        chat["Chat"]
        charts["Your chart components<br>Vega-Lite for unusual questions<br>Table and summary"]
    end
    subgraph middle["Agent"]
        agent["Agent"]
        model["Model"]
    end
    subgraph services["Your services and data"]
        source[("Source systems")]
        metric["Metric service<br>unit cost = cost ÷ deliveries"]
        store[("Dataset store")]
        check["Checker"]
        history[("Chart history")]
    end
    chat -- "question" --> agent
    agent -- "event stream" --> chat
    agent <--> model
    agent -. "metric name" .-> metric
    metric -- "ID and profile" --> agent
    source --> metric
    metric -- "rows" --> store
    store == "rows this reader may see" ==> charts
    agent -. "chart form" .-> check
    check -. "checked form" .-> charts
    check -- "checks columns" --> store
    check -- "saves" --> history
```

The same flow in words:

1. The question goes from the chat to the agent, which works with the model.
2. The agent asks the metric service for a metric by name. The metric service calculates it from your source systems, saves the rows in the dataset store, and returns an ID and a short profile.
3. The agent sends the model's chart form to the checker, which compares it with the dataset's real columns.
4. The checked form goes to the reader's browser, and a copy is saved in the chart history.
5. The browser fetches only the rows this reader may see, straight from the dataset store, and your component draws the chart.

The model sees a dataset's ID and a short profile (its columns, range and totals), never the rows. The metric service holds each formula once, so cost per delivery means the same thing in every chart.

### How each question finds the right chart

Each question goes down this list and stops at the first step that can answer it.

```mermaid
flowchart TD
    q["A question arrives"] --> a{"Is the answer<br>one number?"}
    a -- "Yes" --> a1["Write a sentence.<br>No chart needed."]
    a -- "No" --> b{"Does an everyday<br>chart fit?"}
    b -- "Yes" --> b1["Way 4: fill in the form<br>for your component."]
    b -- "No" --> c{"Can the chart<br>language draw it?"}
    c -- "Yes" --> c1["Way 3: write a recipe<br>and check it."]
    c -- "No" --> d{"Is this an analyst<br>with their own file?"}
    d -- "Yes" --> d1["Way 2: write code in a sandbox<br>and show the code."]
    d -- "No" --> e1["Say so plainly, and show<br>the closest table."]
```

| Example question | Where it stops | What the person gets |
|---|---|---|
| What did a delivery in South cost in July? | One number | "A delivery in South cost $73.60 in July." |
| How is cost per delivery trending by region? | Way 4 | Your line chart, titled by code |
| Plot total cost against cost per delivery for every depot, sized by deliveries | Way 3 | A dot chart. The two summer depots, at the top left, cost little in total and over $150 per delivery. |
| Fit a curve to my export and find the size where depots stop getting cheaper | Way 2 | A chart **with its code**, so the analyst can check the method |
| Which route did each driver take? | None of these | "We don't record routes, so I can't draw that. Here's how many deliveries each region made this year: North 62,064, South 24,354, West 12,327." |

### Six checks before a chart appears

1. **Right shape.** The form matches its schema. Several AI providers can enforce this while the model writes.
2. **Real columns.** Every name exists in this dataset.
3. **Sensible use.** Dates on the date axis, no averaged ratios, no 40-slice pies.
4. **Allowed to see it.** This person may view this region.
5. **Repair.** If a check fails, return a precise error and let the model try again, twice at most.
6. **Fall back.** Show a small table and say why. Never show an empty chart.

### Habits that keep it trustworthy

- **Let code write the title.** "Cost per delivery, South only, Jan to Dec 2026, data as of Dec 18" comes from the form, so a wrong choice is visible.
- **Save what was shown.** Store the form, the rows, the date and the component version. Offer "refresh" as a button that makes a new version. Never change an old chart silently.
- **Measure correctness, not just success.** Keep 100 real questions with known answers. Run them after each change, five times each, because models vary.
- **Give every chart a table and a sentence.** They help people who can't see the chart, and they're the fallback when drawing fails.

### An order to build it in

1. **One honest chart.** The cost per delivery trend, with the metric service, the checker and a table. *Test:* no figure on screen that isn't in the data.
2. **Five everyday charts.** Add cost against budget, region comparison, depot ranking and this month against last. *Test:* your 100 questions.
3. **Memory.** Save and reopen charts. *Test:* last month's chat looks the same today.
4. **The long tail.** Add the chart language with checks. *Test:* record how often it's used, and for what.
5. **Other windows.** Package the components as an MCP App, and consider A2UI for panels. *Test:* one component serves every place.

---

## Glossary

| Term | Meaning |
|---|---|
| **A2A** | Agent to agent. A standard way for one agent to hand work to another. |
| **A2UI** | Agent to user interface. A standard way for an agent to describe a panel made from your app's own parts. |
| **AG-UI** | Agent–User Interaction Protocol. A stream of events between an agent and your app. |
| **Agent** | The program around a model that runs tools and repeats until there's an answer. |
| **Catalog** | In A2UI, the list of parts an agent is allowed to use. |
| **Chart grammar** | A language for describing charts by combining parts. Vega-Lite is one. |
| **Checker** | Your code that compares what the model wrote with what exists and what's allowed. |
| **Component** | A ready-made piece of a page, such as a chart or a button. |
| **Cost per delivery** | Total cost divided by number of deliveries. Called `unit_cost` in the code. |
| **Dataset ID** | A short name, such as ds_123, for rows kept on your server. The model uses the name and never the rows. |
| **Generative UI** | An assistant answering with working parts of an interface, not only words. |
| **Host** | In MCP, the assistant a person is using, such as Claude or ChatGPT. |
| **Iframe** | A window in a web page that shows another page. Sandboxed means it's locked down. |
| **JSON** | A plain-text format for names and values that programs exchange. |
| **JSON Patch** | A standard list of small changes to a piece of JSON. |
| **JSON-RPC** | A simple format for requests and replies between programs. |
| **MCP** | Model Context Protocol. A standard plug between assistants and outside systems. |
| **MCP App** | An MCP tool that brings its own web page, shown inside the assistant. |
| **Model** | The AI itself. It reads and writes text. |
| **PNG** | A common picture file: a grid of coloured dots. |
| **Prompt injection** | Instructions hidden in data, written to trick a model. |
| **Protocol** | An agreed way for programs to talk. |
| **Rendering** | Turning data or a description into something you can see. |
| **Sandbox** | A locked-down place to run code nobody has reviewed. |
| **Schema** | The rules for a piece of JSON: allowed names and values. |
| **Spec** | Short for specification. Here, a chart recipe. |
| **Token** | The unit a model reads and writes, about four characters. |
| **Tool** | A function the model may ask the agent to run. |
| **Vega-Lite** | A free, widely used chart language. |

---

## What was actually run

This is the text version of a web paper that used a different example business. The names changed here, and the numbers in the data didn't.

| Item | Status |
|---|---|
| Python charts in ways 1 and 2 | Run again for this version. The pictures are their real output. |
| The mistake test | Run again with this example, on Vega-Lite 6.5.0 and Python 3.13.1. All 13 results were the same as before. |
| Message lengths, waiting times, costs and data sizes | Worked out again for this version's messages and data. |
| Charts per second, drawing times and memory | Measured for the web version on December 18, 2026, on one Windows desktop with eight threads, using matplotlib 3.11.1. Not repeated, because the number of values is the same. |
| Component and checks in way 4 | Run. The replies shown are real. |
| A2UI messages in way 5 | The web version's messages passed the official 1.0 schemas. This version's layout passed the paper's own checker, and wasn't put through the official schemas again. TrendChart is this paper's own part. |
| MCP App in way 6 | A small app runs in the web version and uses message names from the specification. It hasn't been tested in Claude or ChatGPT. |
| The model's messages | Written for this paper to show typical output. They weren't captured from a live model. |
| The recommended system as a whole | A design. It hasn't been built or tested end to end. |

## Sources

- [A2UI 1.0 specification](https://a2ui.org/specification/v1.0-a2ui/), [catalogs](https://a2ui.org/concepts/catalogs/) and [announcement](https://developers.googleblog.com/en/a2ui-10-build-delightful-fast-reliable-agentic-experiences/)
- [What is MCP?](https://modelcontextprotocol.io/docs/getting-started/intro)
- [MCP Apps specification](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx) and [announcement](https://blog.modelcontextprotocol.io/posts/2026-01-26-mcp-apps/)
- [OpenAI plugins reference](https://developers.openai.com/plugins/reference), on who sees structuredContent
- [AG-UI introduction](https://docs.ag-ui.com/introduction) and [events](https://docs.ag-ui.com/sdk/js/core/events)
- [Vega-Lite](https://vega.github.io/vega-lite/)
- [Flint](https://www.microsoft.com/en-us/research/blog/flint-a-visualization-language-for-the-ai-era/), Microsoft Research, 2026
- [VisEval](https://arxiv.org/html/2407.00981v2), 2024, Table 2
- [Text2Vis](https://arxiv.org/html/2507.19969v1), 2025
- [Semantic Layers for Reliable LLM-Powered Data Analytics](https://arxiv.org/abs/2604.25149), 2026
- [Vercel AI SDK: generative user interfaces](https://ai-sdk.dev/docs/ai-sdk-ui/generative-user-interfaces)
