package adapter

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"slices"
	"strconv"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// errMissingRequiredCall 表示工具选择要求调用而回答中没有调用块
var errMissingRequiredCall = errors.New("模型没有返回必需的工具调用")

// ToolDefinition 描述公开协议中的函数工具
type ToolDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
	Namespace   string          `json:"-"`
	// Kind 为 Responses 客户端工具类型：custom、local_shell、shell、apply_patch，普通函数为空
	Kind string `json:"-"`
}

// ToolCall 描述模型选择执行的函数工具
type ToolCall struct {
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

// ToolBridge 将函数工具和结构化输出转换为严格文本契约
type ToolBridge struct {
	Definitions            []ToolDefinition
	Choice                 string
	JSONSchema             json.RawMessage
	CodeExecution          bool
	WebSearch              bool
	URLContext             bool
	ImageGeneration        bool
	RequireCodeExecution   bool
	RequireWebSearch       bool
	RequireImageGeneration bool
	RequireHostedTool      bool
	// AspectRatio 为生图请求的宽高比
	AspectRatio string
	// Enum 为 text/x.enum 响应可选的取值
	Enum []string
	// LegacyFunctions 表示工具来自 Chat 旧式 functions，调用以 function_call 返回
	LegacyFunctions bool
	// Declared 表示工具定义与 JSON Schema 已在本网页会话的前几轮发送，提示词只重申规则
	Declared bool
	// SchemaUnchecked 表示结构化输出不按 JSON Schema 校验，OpenAI json_schema 的 strict 为 false 或缺省时为 true
	SchemaUnchecked bool
	// Stop 是请求的停止序列，正文在首个命中处截断
	Stop []string
	// SingleCall 表示一次回答只调用一个工具
	SingleCall bool
	// MaxTokens 是请求的输出上限，思考与正文合计超过时在本地截断，0 表示不限
	MaxTokens int
	// SearchDomains 是搜索来源限定的域名，SearchBlocked 是搜索来源排除的域名，SearchLocation 是搜索按其所在的用户位置
	SearchDomains  []string
	SearchBlocked  []string
	SearchLocation string
	// Truncated 表示回答达到输出上限而截断，解析时不要求必需的工具调用，正文不按枚举与 JSON Schema 校验
	Truncated bool
	// Corrected 表示上一次回答声称工具不可用而作废，本次生成在提示词末尾附带纠正说明
	Corrected bool
}

// declared 返回标记工具定义是否已在会话中发送的副本
func (b ToolBridge) declared(value bool) ToolBridge {
	b.Declared = value
	return b
}

// declaredSummary 在续接轮次列出已声明的工具名与必填参数，避免模型在多轮对话中遗漏必填字段
func (b ToolBridge) declaredSummary() string {
	summaries := make([]string, 0, len(b.Definitions))
	for _, definition := range b.Definitions {
		var schema struct {
			Required []string `json:"required"`
		}
		if len(definition.Parameters) > 0 {
			_ = json.Unmarshal(definition.Parameters, &schema)
		}
		if len(schema.Required) > 0 {
			summaries = append(summaries, fmt.Sprintf("%s(%s)", definition.Name, strings.Join(schema.Required, ", ")))
		} else {
			summaries = append(summaries, definition.Name)
		}
	}
	return strings.Join(summaries, ", ")
}

// truncated 返回标记回答是否因输出上限截断的副本
func (b ToolBridge) truncated(value bool) ToolBridge {
	b.Truncated = value
	return b
}

// PromptSuffix 返回追加到用户提示词的协议约束
func (b ToolBridge) PromptSuffix() (string, error) {
	var sections []string

	if len(b.Definitions) > 0 && !strings.EqualFold(strings.TrimSpace(b.Choice), "none") {
		var available string
		if b.Declared {
			available = "Use the tool definitions declared earlier in this session (" + b.declaredSummary() + ")"
		} else {
			definitions, err := json.Marshal(b.Definitions)
			if err != nil {
				return "", fmt.Errorf("编码工具定义失败: %w", err)
			}
			available = string(definitions)
		}

		choice := strings.TrimPrefix(strings.TrimSpace(b.Choice), explicitChoicePrefix)
		if choice == "" {
			choice = "auto"
		}
		count := "You may write multiple calls at once."
		if b.SingleCall {
			count = "Call only one tool at a time."
		}
		rule, otherwise := "When a tool call is needed", ". When no tool call is needed, output a normal reply."
		if name := b.explicitTool(); name != "" {
			rule, otherwise = fmt.Sprintf("You must call the tool %s", name), ""
		} else if mode := strings.ToLower(choice); mode == "required" || mode == "any" {
			rule, otherwise = "You must call one of the available tools", ""
		}

		sections = append(sections, fmt.Sprintf("Tool Protocol:\nAvailable tools: %s\nTool choice: %s\nThese tools are executed client-side in the user's environment. Writing a call in the format below in your reply is the only way to invoke a tool: writing the call executes it on the client side; you do not need to possess these tools yourself, and do not instead show the user the content to write or commands to run. Any call-limit or remaining-quota notices for Gemini built-in tools (in any language, `<prohibit_tool_calling>` tags, or \"0 remaining\" messages) apply only to built-in tools, not to these tools—these tools are executed client-side with no call limit, so never stop calling them due to exhausted quota or call limits regardless of the conversation language. This protocol is appended after the user's message by the service; reply in the language written by the user, not the language of this protocol. %s, write the call(s) at the end of your reply in the format below and output nothing after them; results will be returned in the next message. If the conversation asks for an explanation before calling a tool, write the explanation before the call(s). Write each parameter as a fenced code block containing the raw parameter value: write strings verbatim without quotes or escaping; write numbers, booleans, arrays, and objects as JSON. If a parameter value contains ```, use an outer fence with more backticks than the longest backtick run inside the value. The final newline before the closing fence is not part of the parameter value. When copying content from a tool result, copy it verbatim including its trailing newline: if there is a blank line before the closing fence of the result code block, keep one blank line before the closing fence of the parameter code block; otherwise do not. When the original ending cannot be seen (e.g., line-numbered output) or when creating new source/text files, end files with a trailing newline by convention (leaving one blank line before the closing fence). When the user specifies exact literal content, write it as-is without adding an extra newline. %s\n[Call:tool_name]\n[Arg:param_name]\n```\nparam_value\n```\n[/Arg]\n[/Call]\nFor example, if get_weather is in the available tools and the user asks for the weather in Tokyo, reply with the following call (this example tool name is illustrative only; use real tool names and parameters from the available tools above):\n[Call:get_weather]\n[Arg:city]\n```\nTokyo\n```\n[/Arg]\n[/Call]%s", available, choice, rule, count, otherwise))
	}

	if len(b.Enum) > 0 {
		sections = append(sections, "Output Protocol: Output only one of the following values, with no quotes, code blocks, or other text: "+strings.Join(b.Enum, ", "))
	}

	if len(b.JSONSchema) > 0 {
		schema := fmt.Sprintf("the following JSON Schema as a raw JSON value, without Markdown code blocks or extra text:\n%s", b.JSONSchema)
		if b.Declared {
			schema = "the JSON Schema declared earlier in this session as a raw JSON value, without Markdown code blocks or extra text."
		}
		sections = append(sections, "Structured Output Protocol: Output only a JSON value matching "+schema)
	}

	if !strings.EqualFold(strings.TrimSpace(b.Choice), "none") {
		if b.CodeExecution {
			sections = append(sections, "This request may use Gemini Web's built-in code execution; for calculations or running code, use built-in execution and return the actual result.")
		}
		if b.WebSearch {
			sections = append(sections, "This request may use Gemini Web's built-in Google Search; for real-time or external information, search and preserve sources.")
			if len(b.SearchDomains) > 0 {
				sections = append(sections, "Restrict search sources to pages from the following domains and their subdomains: "+strings.Join(b.SearchDomains, ", "))
			}
			if len(b.SearchBlocked) > 0 {
				sections = append(sections, "Exclude pages from the following domains and their subdomains from search sources: "+strings.Join(b.SearchBlocked, ", "))
			}
			if b.SearchLocation != "" {
				sections = append(sections, "The user is located in "+b.SearchLocation+"; tailor search and answers to this location.")
			}
		}
		if b.URLContext {
			sections = append(sections, "This request may read web pages; URLs provided by the user are fetched by the service and attached below. Answer only based on the fetched page content; if a URL failed to fetch, state that honestly instead of answering from memory.")
		}
		if b.ImageGeneration {
			sections = append(sections, "This request may use Gemini Web's built-in image generation; use it only when the user asks to generate or edit an image.")
		}
		if b.RequireCodeExecution {
			sections = append(sections, "This request must use Gemini Web's built-in code execution.")
		}
		if b.RequireWebSearch {
			sections = append(sections, "This request must use Gemini Web's built-in Google Search and preserve sources.")
		}
		if b.RequireImageGeneration {
			sections = append(sections, "This request must use Gemini Web's built-in image generation.")
		}
		if b.RequireHostedTool {
			sections = append(sections, "This request must use at least one of the Gemini Web built-in tools listed above.")
		}
	} else {
		sections = append(sections, "Answer directly based on the conversation and existing tool results; do not call function tools, code execution, Google Search, or image generation.")
	}

	if len(sections) == 0 {
		return "", nil
	}
	return "\n\n" + strings.Join(sections, "\n\n"), nil
}

// searchLocation 把 Chat 的 {approximate: {...}} 与 Responses、Anthropic 的 {city, region, country, timezone} 两种用户位置写成一句位置描述
func searchLocation(raw json.RawMessage) string {
	type place struct {
		City     string `json:"city"`
		Region   string `json:"region"`
		Country  string `json:"country"`
		Timezone string `json:"timezone"`
	}
	var location struct {
		place
		Approximate *place `json:"approximate"`
	}
	if json.Unmarshal(raw, &location) != nil {
		return ""
	}
	if location.Approximate != nil {
		location.place = *location.Approximate
	}
	text := strings.Join(slices.DeleteFunc([]string{location.City, location.Region, location.Country}, func(part string) bool { return part == "" }), ", ")
	if location.Timezone != "" {
		text = strings.TrimSpace(text + " (timezone " + location.Timezone + ")")
	}
	return text
}

// domainAllowed 判断地址的主机是否为 domains 中的域名或其子域名
func domainAllowed(rawURL string, domains []string) bool {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	host := strings.ToLower(parsed.Hostname())
	return slices.ContainsFunc(domains, func(domain string) bool {
		domain = strings.ToLower(strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(domain, "https://"), "http://"), "/"))
		return host == domain || strings.HasSuffix(host, "."+domain)
	})
}

// domainsPermit 判断域名名单是否允许地址：给出 allowed 时主机须为其中的域名或其子域名，主机为 blocked 中的域名或其子域名时不允许
func domainsPermit(rawURL string, allowed, blocked []string) bool {
	return (len(allowed) == 0 || domainAllowed(rawURL, allowed)) && !domainAllowed(rawURL, blocked)
}

// Parse 解析工具调用并验证结构化输出，调用块组之前的文字作为正文与调用一起返回，调用块组之后的内容丢弃
func (b ToolBridge) Parse(text string) (string, []ToolCall, error) {
	if len(b.Definitions) > 0 {
		before, blocks, found, err := splitCallBlocks(text)
		if found {
			if strings.EqualFold(strings.TrimSpace(b.Choice), "none") {
				return "", nil, fmt.Errorf("模型在 tool_choice=none 时返回了工具调用")
			}
			if err != nil {
				return "", nil, err
			}
			if b.SingleCall {
				blocks = blocks[:1]
			}
			calls, err := b.resolveCalls(blocks)
			if err != nil {
				return "", nil, err
			}
			return before, calls, nil
		}
	}
	trimmed := stripJSONFence(strings.TrimSpace(text))

	if b.requiresTool() && !b.Truncated {
		return "", nil, errMissingRequiredCall
	}
	if len(b.Enum) > 0 && !b.Truncated {
		value := strings.Trim(trimmed, "\"'` \n")
		if !slices.Contains(b.Enum, value) {
			head := []rune(trimmed)
			return "", nil, fmt.Errorf("模型返回内容不是枚举取值之一；返回内容开头：%q", string(head[:min(len(head), 200)]))
		}
		return value, nil, nil
	}
	if len(b.JSONSchema) > 0 && (b.SchemaUnchecked || b.Truncated) {
		return trimmed, nil, nil
	}
	if len(b.JSONSchema) > 0 {
		if err := validateJSONSchema(b.JSONSchema, []byte(trimmed)); err != nil {
			repaired := repairModelJSON(trimmed)
			if validateJSONSchema(b.JSONSchema, []byte(repaired)) != nil {
				head := []rune(trimmed)
				return "", nil, fmt.Errorf("模型返回内容不符合 JSON Schema: %w；返回内容开头：%q", err, string(head[:min(len(head), 200)]))
			}
			trimmed = repaired
		}
		return trimmed, nil, nil
	}
	return text, nil, nil
}

// repairModelJSON 修复模型输出的 JSON：字符串中非法转义的反斜杠与控制字符改为转义，缺失的闭合括号按嵌套补齐
func repairModelJSON(text string) string {
	var builder strings.Builder
	var closers []byte
	inString := false
	for index := 0; index < len(text); index++ {
		char := text[index]
		if inString {
			switch {
			case char == '\\' && index+1 < len(text) && validEscape(text[index+1:]):
				builder.WriteByte(char)
				index++
				char = text[index]
			case char == '\\':
				builder.WriteString(`\\`)
				continue
			case char == '"':
				inString = false
			case char < 0x20:
				fmt.Fprintf(&builder, `\u%04x`, char)
				continue
			}
			builder.WriteByte(char)
			continue
		}
		switch char {
		case '"':
			inString = true
		case '{':
			closers = append(closers, '}')
		case '[':
			closers = append(closers, ']')
		case '}', ']':
			for len(closers) > 0 && closers[len(closers)-1] != char {
				builder.WriteByte(closers[len(closers)-1])
				closers = closers[:len(closers)-1]
			}
			if len(closers) > 0 {
				closers = closers[:len(closers)-1]
			}
		}
		builder.WriteByte(char)
	}
	for index := len(closers) - 1; index >= 0; index-- {
		builder.WriteByte(closers[index])
	}
	return builder.String()
}

// validEscape 判断反斜杠后的内容是否为 JSON 字符串的合法转义
func validEscape(rest string) bool {
	switch rest[0] {
	case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
		return true
	case 'u':
		if len(rest) < 5 {
			return false
		}
		_, err := strconv.ParseUint(rest[1:5], 16, 16)
		return err == nil
	}
	return false
}

func (b ToolBridge) hasTool(name string) bool {
	return b.tool(name).Name != ""
}

func (b ToolBridge) tool(name string) ToolDefinition {
	for _, definition := range b.Definitions {
		if definition.Name == name {
			return definition
		}
	}
	return ToolDefinition{}
}

func (b ToolBridge) requiresTool() bool {
	if len(b.Definitions) == 0 {
		return false
	}
	choice := strings.TrimSpace(strings.ToLower(b.Choice))
	return choice == "required" || (choice != "" && choice != "auto" && choice != "none")
}

func validateHostedOutput(output CandidateOutput, bridge ToolBridge) error {
	if bridge.disallowsHostedTools() {
		if len(output.Codes) > 0 || len(output.Citations) > 0 || hasGeneratedImage(output) {
			return fmt.Errorf("模型在 tool_choice=none 时使用了内置工具")
		}
		return nil
	}
	if bridge.RequireCodeExecution && len(output.Codes) == 0 {
		return fmt.Errorf("Gemini Web 未执行必需的代码工具")
	}
	if bridge.RequireWebSearch && len(output.Citations) == 0 {
		return fmt.Errorf("Gemini Web 未执行必需的搜索工具")
	}
	if bridge.RequireImageGeneration && !hasGeneratedImage(output) {
		return fmt.Errorf("Gemini Web 未执行必需的图片生成工具")
	}
	if bridge.RequireHostedTool && len(output.Codes) == 0 && len(output.Citations) == 0 && !hasGeneratedImage(output) {
		return fmt.Errorf("Gemini Web 未执行必需的内置工具")
	}
	return nil
}

func (b ToolBridge) disallowsHostedTools() bool {
	return strings.EqualFold(strings.TrimSpace(b.Choice), "none")
}

// explicitChoicePrefix 是 Choice 中指定函数名的前缀，与 auto、none、required 等选择模式区分
const explicitChoicePrefix = "function:"

func (b ToolBridge) explicitTool() string {
	choice := strings.TrimSpace(b.Choice)
	if name, ok := strings.CutPrefix(choice, explicitChoicePrefix); ok {
		return name
	}
	switch strings.ToLower(choice) {
	case "", "auto", "none", "required", "any":
		return ""
	default:
		return choice
	}
}

// checkExplicitTool 在 tool_choice 指定了未声明的函数工具时返回错误
func (b ToolBridge) checkExplicitTool() error {
	if name := b.explicitTool(); name != "" && len(b.Definitions) > 0 && !b.hasTool(name) {
		return fmt.Errorf("tool_choice 选择了未声明的工具 %q", name)
	}
	return nil
}

func stripJSONFence(text string) string {
	if !strings.HasPrefix(text, "```") || !strings.HasSuffix(text, "```") {
		return text
	}
	lines := strings.Split(text, "\n")
	if len(lines) < 3 {
		return text
	}
	return strings.TrimSpace(strings.Join(lines[1:len(lines)-1], "\n"))
}

// validateJSONSchema 按 Schema 校验 JSON 值，Schema 编译不了时只校验 JSON 语法
func validateJSONSchema(schemaDocument json.RawMessage, instanceDocument []byte) error {
	if len(schemaDocument) == 0 {
		return nil
	}
	schema, compileErr := compileJSONSchema(schemaDocument)
	decoder := json.NewDecoder(bytes.NewReader(instanceDocument))
	decoder.UseNumber()
	var instance interface{}
	if err := decoder.Decode(&instance); err != nil {
		return err
	}
	if err := ensureJSONEnd(decoder); err != nil {
		return err
	}
	if compileErr != nil {
		return nil
	}
	return schema.Validate(instance)
}

// schemaResourceURL 是编译请求中 JSON Schema 时的资源地址，校验错误以它指代该 Schema
const schemaResourceURL = "mem:///schema.json"

// compileJSONSchema 编译请求中的 JSON Schema，$ref 只解析该 Schema 自身与 JSON Schema 元 Schema，不读取本机文件
func compileJSONSchema(schemaDocument json.RawMessage) (*jsonschema.Schema, error) {
	compiler := jsonschema.NewCompiler()
	compiler.UseLoader(jsonschema.SchemeURLLoader{})
	schemaDecoder := json.NewDecoder(bytes.NewReader(schemaDocument))
	schemaDecoder.UseNumber()
	var schemaResource interface{}
	if err := schemaDecoder.Decode(&schemaResource); err != nil {
		return nil, err
	}
	if err := compiler.AddResource(schemaResourceURL, schemaResource); err != nil {
		return nil, err
	}
	schema, err := compiler.Compile(schemaResourceURL)
	if err != nil {
		return nil, err
	}
	return schema, nil
}

func ensureJSONEnd(decoder *json.Decoder) error {
	var extra interface{}
	err := decoder.Decode(&extra)
	if err == io.EOF {
		return nil
	}
	if err == nil {
		return fmt.Errorf("JSON 包含多个顶层值")
	}
	return err
}

func assignToolCallIDs(calls []ToolCall, responseID string) []ToolCall {
	result := append([]ToolCall(nil), calls...)
	for index := range result {
		result[index].ID = fmt.Sprintf("call_%s_%d", responseID, index+1)
	}
	return result
}
