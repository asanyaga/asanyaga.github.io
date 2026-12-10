---
title: "Agent Evals: Designing an Evaluation Harness"
date: 2026-12-10 08:00:00 +0300
categories: ai-strategy
tags: agents ai evals
excerpt: "Datasets, test cases and evaluators are only useful if something ties them together. An evaluation harness runs the tests, collects the evidence and shows us what we gain or lose every time we change the agent."
---

Suppose we've built a customer service agent and tested it against a hundred different customer service scenarios. We're reasonably satisfied with its performance, but we'd like to reduce its operating costs by switching to a cheaper model.

How do we establish whether the new model is good enough? Can it still handle the more complex customer requests? Does it continue to comply with our business rules? What have we gained or lost by making the change?

An evaluation harness provides us with a systematic way of answering these questions.

In previous editions of this series, we looked at designing [evaluation datasets]({% post_url 2026-11-12-designing-evaluation-datasets-for-ai-agents %}), [test cases]({% post_url 2026-11-18-how-to-design-good-test-cases %}) and [evaluators]({% post_url 2026-11-25-agent-evals-what-should-we-evaluate-and-how %}). In this edition, we'll look at how these components work together. While the previous editions provide useful background, you should be able to follow this article without having read them.

## What is an evaluation harness?

An evaluation harness is the infrastructure that enables us to systematically execute test cases against an agent, collect evidence of its behaviour, evaluate that evidence and analyse the results.

Once we have a harness in place, we can run evaluations whenever we change our agent's prompts, models, tools or underlying architecture.

Let's look at the main components and some of the considerations that go into designing one.

## Defining what to test

An evaluation starts with a dataset containing a collection of test cases. Each test case describes a scenario, the conditions under which it should be executed and our expectations of the agent.

Using the customer service agent example from previous editions, a test case might involve a customer requesting a refund for a pair of damaged headphones.

Our test case would specify:

- The customer's request.
- The initial conditions, such as the customer's identity, order history and refund eligibility.
- The expected outcome, in this case a refund of $120.
- Any mandatory steps, such as verifying refund eligibility before processing the refund.
- Applicable performance requirements, such as execution time and cost.

A dataset might contain hundreds of such scenarios, covering routine requests, more complex interactions, edge cases and situations in which the agent is expected to decline a request.

## Running the evaluations

The evaluation runner is responsible for coordinating the execution of these test cases against a particular configuration of our agent.

An important consideration when evaluating agents is the environment in which they operate. Our customer service agent, for instance, interacts with customer records, order management systems and payment services.

We need an environment where the agent can perform these operations without affecting actual customers. Depending on what we're testing, this could involve simulated services, test databases or sandbox versions of external systems.

We also need to ensure that each execution starts under the appropriate conditions. If an agent successfully refunds an order during one execution, that refund shouldn't inadvertently affect subsequent executions of the same test case.

There is a further complication. An AI agent can behave differently across executions of the same test case, even when we haven't changed its configuration. A single successful execution may therefore tell us relatively little about its reliability. For some scenarios, we may want to repeat the test several times.

## Collecting evidence

Once the agent has executed a test case, we need sufficient evidence to determine how well it performed.

Consider the following response from our customer service agent:

> "I've successfully processed your refund of $120."

To evaluate this interaction, we would need to establish whether:

- The refund was actually processed.
- The correct customer and order were identified.
- The agent verified eligibility before issuing the refund.
- The relevant customer and financial records were updated correctly.
- The execution was within acceptable cost and time limits.

Some of this evidence can be obtained by observing the agent as it executes. We can capture its interactions with models, the tools it calls, the arguments it supplies and the responses it receives.

Other evidence must come from the systems with which the agent interacts. We may, for example, need to inspect the payment records independently to confirm that the refund took place.

What we intend to evaluate should inform what evidence we collect and how we collect it.

## Evaluating the evidence

The harness makes the collected evidence available to our evaluators.

Different evaluators may examine different aspects of the same execution. A straightforward programmatic check could verify the refund amount, while an LLM-based evaluator might assess the quality of the agent's communication with the customer.

For our refund scenario, the evaluation results might look something like this:

| Evaluation criterion | Result |
|---|---|
| Correct refund amount | Pass |
| Order status updated | Pass |
| Refund eligibility verified | Fail |
| Customer communication | Pass |
| Execution time | Pass |
| Execution cost | Pass |

Although the refund was successfully processed, the agent skipped a mandatory verification step.

We should retain these individual evaluation results. An aggregate score alone could easily obscure a failure that has significant business implications.

## Making sense of the results

Let's return to our original question about switching to a cheaper model.

After evaluating both configurations of our agent against the same dataset under comparable conditions, we might obtain the following results:

| Metric | Model A | Model B |
|---|---:|---:|
| Task completion rate | 96% | 94% |
| Process compliance | 98% | 90% |
| Communication quality pass rate | 95% | 97% |
| Average execution cost | $0.08 | $0.03 |
| Median execution time | 14s | 8s |

Model B is considerably cheaper and faster, but its process compliance is noticeably worse.

Before deciding whether to make the switch, we'd want to investigate which processes the agent is failing to follow, how consistently these failures occur and what risks they present to the business.

Having access to the individual evaluation results and the underlying execution evidence allows us to investigate these questions.

For comparisons to be meaningful over time, we should also keep a record of the agent configuration, dataset, evaluators and test environment used in each evaluation run.

## Getting started

An evaluation harness doesn't have to be an elaborate piece of infrastructure.

An initial implementation could consist of a dataset stored in a JSON file, a Python script that executes the test cases, some basic evaluators and structured files containing the execution evidence and results.

As our evaluation requirements grow, we might introduce more sophisticated test environments, automated evidence collection, concurrent execution, dashboards and integration with our software delivery pipeline. Evaluation frameworks such as [DeepEval](https://github.com/confident-ai/deepeval) can also save us a considerable amount of implementation effort.

I'd encourage teams to start building their evaluation harness early in the development of an agent. Having a baseline against which to evaluate subsequent changes makes it considerably easier to experiment with the agent as its development progresses.
