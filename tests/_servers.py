"""Import this before a server of ``http.server`` starts.

``HTTPServer`` asks the network for the name of 127.0.0.1, which nobody here needs. On the
Macs of GitHub, no answer comes for 35 seconds. It also lets five connections wait. Linux
drops any more, and whoever had one tries again after a pause that is twice as long each
time, up to minutes. macOS resets them.
"""

import http.server
import socketserver


def _bind(server):
    socketserver.TCPServer.server_bind(server)
    server.server_name, server.server_port = server.server_address[:2]


http.server.HTTPServer.server_bind = _bind
http.server.HTTPServer.request_queue_size = 256
