import streamlit as st
import pandas as pd
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import trafilatura
import json
import time

# 尝试导入dashscope，若失败则提示安装
try:
    import dashscope
    from dashscope import Generation
except ImportError:
    st.error("请安装dashscope库：pip install dashscope")
    st.stop()

# ==================== 硬编码 API 密钥 ====================
# 请将下方字符串替换为您自己的 DashScope API Key
DASHSCOPE_API_KEY = "sk-2eef142cb19e45a4ae8dbb8df3aeb456"   # <-- 在此填入您的密钥
dashscope.api_key = DASHSCOPE_API_KEY
# ========================================================

# 页面配置
st.set_page_config(page_title="Qwen网页文章抓取工具（自动翻页·JSON输出）", layout="wide")
st.title("🤖 通义千问驱动：文章链接识别与内容抓取（自动翻页）")
st.markdown("输入一个或多个网址，Qwen大模型将分析页面结构，识别文章链接、翻页链接，并持续抓取所有文章内容，结果保存为JSON文件。")

# 侧边栏配置（只保留模型选择）
with st.sidebar:
    st.header("⚙️ 配置")
    model_name = st.selectbox("模型选择", ["qwen-max", "qwen-plus", "qwen-turbo"], index=0)
    st.markdown("---")
    st.markdown("**使用说明**\n1. 输入网址（每行一个）\n2. 点击开始抓取\n3. 等待结果并下载JSON\n\n*API密钥已内置于代码中*")

# 主界面
urls_input = st.text_area("输入网址（每行一个）", height=100, value="https://www.technologyreview.com/")
start_button = st.button("🚀 开始抓取")

# 会话状态存储结果
if 'results' not in st.session_state:
    st.session_state.results = []
if 'log' not in st.session_state:
    st.session_state.log = []


def log_message(msg):
    """添加日志并刷新显示"""
    st.session_state.log.append(msg)
    log_area.text("\n".join(st.session_state.log[-10:]))  # 显示最近10条


def fetch_html(url):
    """获取网页HTML，返回BeautifulSoup对象"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, 'lxml')
    except Exception as e:
        log_message(f"❌ 获取页面失败: {url} - {str(e)}")
        return None


def extract_all_links(soup, base_url):
    """提取页面中所有链接并转换为绝对URL，去重"""
    links = set()
    for a in soup.find_all('a', href=True):
        href = a['href'].strip()
        if href and not href.startswith('#') and not href.startswith('javascript:'):
            absolute = urljoin(base_url, href)
            if absolute.startswith('http'):
                links.add(absolute)
    return list(links)


def llm_filter_article_links(links, page_text, model):
    """调用通义千问从链接列表中筛选出文章链接"""
    if not links:
        return []

    # 限制链接数量，避免token过多（但保留全部链接，只截取前100个以防万一）
    links_sample = links[:100]
    page_preview = page_text[:2000]  # 页面文本预览

    system_prompt = "你是一个专业的网页分析助手。请分析以下网页内容及其包含的链接，识别出哪些链接指向**独立文章页面**（如新闻、博客、报道等，而不是分类页、关于页、登录页等）。只返回JSON数组，不要额外解释。"
    user_prompt = f"""网页内容预览：
{page_preview}

所有链接列表（每行一个URL）：
{chr(10).join(links_sample)}

请返回一个JSON数组，只包含属于文章页面的URL。判断标准：
- URL通常包含日期（如/2026/03/12/）或文章标题关键词
- 链接文本有意义，不是“更多”、“点击这里”等
- 链接指向的内容应为独立文章，而非列表或聚合页

示例输出：["https://...", "https://..."]"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = Generation.call(
            model=model,
            messages=messages,
            result_format='message',
            temperature=0.1,
        )
        if response.status_code == 200:
            content = response.output.choices[0].message.content
            start = content.find('[')
            end = content.rfind(']') + 1
            if start != -1 and end > start:
                json_str = content[start:end]
                data = json.loads(json_str)
                if isinstance(data, list):
                    return data
            log_message("⚠️ 大模型返回格式异常，无法解析为JSON数组")
            return []
        else:
            log_message(f"❌ API调用失败: {response.message}")
            return []
    except Exception as e:
        log_message(f"❌ 大模型调用异常: {str(e)}")
        return []


def llm_find_next_page(soup, base_url, model):
    """调用通义千问分析当前页链接，找出下一页的URL（如果有）"""
    all_links = extract_all_links(soup, base_url)
    if not all_links:
        return None

    # 获取页面文本预览（用于上下文）
    page_text = soup.get_text(separator=' ', strip=True)[:1500]
    links_sample = all_links[:50]  # 链接太多可能影响效果，取前50个

    system_prompt = "你是一个网页分析助手。请根据当前页面的链接列表，找出指向**下一页**的URL（通常包含'下一页'、'older'、'next'等字样，或页码数字递增）。如果存在，返回该URL；否则返回空字符串。只返回URL本身，不要额外解释。"
    user_prompt = f"""网页内容预览：
{page_text}

当前页所有链接（每行一个URL）：
{chr(10).join(links_sample)}

请分析哪个链接指向下一页。如果存在，返回完整的URL；否则返回空字符串。"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = Generation.call(
            model=model,
            messages=messages,
            result_format='message',
            temperature=0.1,
        )
        if response.status_code == 200:
            content = response.output.choices[0].message.content.strip()
            # 简单清理：如果内容被引号包裹，去除
            if content.startswith('"') and content.endswith('"'):
                content = content[1:-1]
            if content.startswith("'") and content.endswith("'"):
                content = content[1:-1]
            if content and content.startswith('http'):
                return content
            else:
                return None
        else:
            log_message(f"❌ 翻页API调用失败: {response.message}")
            return None
    except Exception as e:
        log_message(f"❌ 翻页大模型调用异常: {str(e)}")
        return None


def extract_article_content(url):
    """使用trafilatura提取文章标题和正文，若失败则用简单方法"""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            result = trafilatura.extract(downloaded, include_comments=False, include_tables=False, no_fallback=False)
            if result:
                soup = BeautifulSoup(downloaded, 'lxml')
                title = soup.find('title').text if soup.find('title') else ''
                if title:
                    title = title.strip()
                return title, result
        # 如果trafilatura失败，尝试用BeautifulSoup提取正文（简单策略）
        soup = fetch_html(url)
        if soup:
            title = soup.find('title').text.strip() if soup.find('title') else '无标题'
            paragraphs = soup.find_all('p')
            text = '\n'.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
            return title, text if text else "无法提取正文"
        return "提取失败", "无法获取内容"
    except Exception as e:
        log_message(f"❌ 提取文章内容失败: {url} - {str(e)}")
        return "错误", str(e)


def process_website(start_url, model):
    """处理单个网站：支持翻页，持续抓取所有文章"""
    log_message(f"🔍 开始处理网站: {start_url}")
    visited_pages = set()       # 记录已经访问过的页面URL，防止循环
    all_articles = []           # 当前网站所有文章
    current_url = start_url
    page_num = 1

    while current_url and current_url not in visited_pages:
        visited_pages.add(current_url)
        log_message(f"📄 正在抓取第 {page_num} 页: {current_url}")

        soup = fetch_html(current_url)
        if not soup:
            break

        # 提取所有链接并让大模型筛选文章链接
        all_links = extract_all_links(soup, current_url)
        if not all_links:
            log_message("⚠️ 页面无任何链接，跳过")
            break

        page_text = soup.get_text(separator=' ', strip=True)
        article_links = llm_filter_article_links(all_links, page_text, model)
        log_message(f"✅ 第 {page_num} 页识别到 {len(article_links)} 个文章链接")

        # 抓取本页所有文章
        if article_links:
            # 去重（防止同一页内重复链接）
            unique_links = list(set(article_links))
            log_message(f"⏳ 开始抓取本页 {len(unique_links)} 篇文章...")
            for i, url in enumerate(unique_links):
                log_message(f"   ({i+1}/{len(unique_links)}) 抓取: {url}")
                title, content = extract_article_content(url)
                all_articles.append({
                    '来源网站': start_url,
                    '所在页码': current_url,
                    '文章URL': url,
                    '标题': title,
                    '正文': content[:],        # 完整正文
                    '正文长度': len(content)
                })
                time.sleep(0.5)  # 礼貌延迟

        # 寻找下一页
        next_url = llm_find_next_page(soup, current_url, model)
        if next_url and next_url not in visited_pages:
            log_message(f"➡️ 找到下一页: {next_url}")
            current_url = next_url
            page_num += 1
        else:
            if next_url and next_url in visited_pages:
                log_message("⚠️ 下一页已访问过，停止翻页")
            else:
                log_message("🏁 未找到下一页或翻页识别失败，结束本网站抓取")
            break

        # 无硬性页数上限，依靠翻页识别自动停止

    log_message(f"✅ 网站 {start_url} 抓取完成，共获得 {len(all_articles)} 篇文章")
    return all_articles


# 创建日志显示区域
log_area = st.empty()

if start_button:
    # API密钥已在代码顶部设置，无需检查
    urls = [u.strip() for u in urls_input.split('\n') if u.strip()]
    if not urls:
        st.warning("请输入至少一个网址")
        st.stop()

    st.session_state.results = []
    st.session_state.log = []

    all_articles = []
    total_sites = len(urls)
    site_progress = st.progress(0, text="整体进度")

    for idx, start_url in enumerate(urls):
        log_message(f"\n=== 开始处理网站 {idx + 1}/{total_sites}: {start_url} ===")
        articles = process_website(start_url, model_name)
        all_articles.extend(articles)
        site_progress.progress((idx + 1) / total_sites)

    site_progress.empty()

    if all_articles:
        st.session_state.results = all_articles
        df = pd.DataFrame(all_articles)
        st.success(f"✅ 抓取完成！共获取 {len(all_articles)} 篇文章")

        # 显示结果表格
        st.dataframe(df[['来源网站', '所在页码', '标题', '文章URL']], use_container_width=True)

        # 下载 JSON 文件
        json_str = json.dumps(all_articles, ensure_ascii=False, indent=2)
        st.download_button(
            label="📥 下载 JSON 文件",
            data=json_str,
            file_name="抓取文章.json",
            mime="application/json"
        )
    else:
        st.warning("未抓取到任何文章，请检查网址或调整配置")

# 显示历史结果（如果有）
elif st.session_state.results:
    st.subheader("📊 上次抓取结果")
    df = pd.DataFrame(st.session_state.results)
    st.dataframe(df[['来源网站', '标题', '文章URL']], use_container_width=True)
    json_str = json.dumps(st.session_state.results, ensure_ascii=False, indent=2)
    st.download_button(
        label="📥 下载 JSON 文件",
        data=json_str,
        file_name="抓取文章.json",
        mime="application/json"
    )